import RealityKit
import simd
import CoreGraphics
import Metal

/// A quad-per-element mesh (points / Gaussian discs) whose vertices are rewritten in place each frame.
/// Per-element colour comes from a palette texture (uv -> texel), because RealityKit has no vertex-colour semantic.
@MainActor
final class SplatMesh {
    struct Vtx { var pos: SIMD3<Float>; var uv: SIMD2<Float> }   // stride 32 (16-byte aligned)
    let capacity: Int
    let mesh: LowLevelMesh
    private(set) var resource: MeshResource?
    private let paletteW = 256

    init(capacity: Int) throws {
        self.capacity = capacity
        var d = LowLevelMesh.Descriptor()
        d.vertexAttributes = [.init(semantic: .position, format: .float3, offset: 0), .init(semantic: .uv0, format: .float2, offset: 16)]
        d.vertexLayouts = [.init(bufferIndex: 0, bufferStride: MemoryLayout<Vtx>.stride)]
        d.vertexCapacity = capacity * 4
        d.indexCapacity = capacity * 6
        d.indexType = .uint32
        mesh = try LowLevelMesh(descriptor: d)
        mesh.withUnsafeMutableIndices { raw in
            let p = raw.bindMemory(to: UInt32.self)
            for i in 0..<capacity {
                let v = UInt32(i * 4), o = i * 6
                p[o] = v; p[o + 1] = v + 1; p[o + 2] = v + 2; p[o + 3] = v; p[o + 4] = v + 2; p[o + 5] = v + 3
            }
        }
    }

    func makeResource() async throws -> MeshResource {
        let r = try await MeshResource(from: mesh); resource = r; return r
    }

    /// UV of element i inside the palette texture.
    func paletteUV(_ i: Int, rows: Int) -> SIMD2<Float> {
        SIMD2((Float(i % paletteW) + 0.5) / Float(paletteW), 1 - (Float(i / paletteW) + 0.5) / Float(rows))
    }

    func makePalette(colors: [SIMD3<Float>]) throws -> TextureResource {
        let rows = max(1, (max(colors.count, capacity) + paletteW - 1) / paletteW)
        var px = [UInt8](repeating: 255, count: paletteW * rows * 4)
        for (i, c) in colors.enumerated() where i < paletteW * rows {
            px[i * 4] = UInt8(max(0, min(255, c.x * 255))); px[i * 4 + 1] = UInt8(max(0, min(255, c.y * 255))); px[i * 4 + 2] = UInt8(max(0, min(255, c.z * 255)))
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        let img = px.withUnsafeMutableBytes { raw -> CGImage in
            let ctx = CGContext(data: raw.baseAddress, width: paletteW, height: rows, bitsPerComponent: 8, bytesPerRow: paletteW * 4, space: cs,
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            return ctx.makeImage()!
        }
        return try TextureResource(image: img, options: .init(semantic: .color, mipmapsMode: .none))
    }

    /// Rewrite quads. `colors.count` defines the palette rows; call `setUVs` once after palette creation.
    func setUVs(count: Int) {
        let rows = max(1, (max(count, capacity) + paletteW - 1) / paletteW)
        mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
            let p = raw.bindMemory(to: Vtx.self)
            for i in 0..<count { let uv = paletteUV(i, rows: rows); for k in 0..<4 { p[i * 4 + k].uv = uv } }
        }
    }

    func update(_ s: PosedSplats) {
        let n = min(s.centers.count, capacity)
        var mn = SIMD3<Float>(repeating: .infinity), mx = SIMD3<Float>(repeating: -.infinity)
        mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
            let p = raw.bindMemory(to: Vtx.self)
            for i in 0..<n {
                let c = s.centers[i], u = s.axisU[i], v = s.axisV[i]
                p[i * 4].pos = c - u - v; p[i * 4 + 1].pos = c + u - v; p[i * 4 + 2].pos = c + u + v; p[i * 4 + 3].pos = c - u + v
                mn = simd_min(mn, c - abs(u) - abs(v)); mx = simd_max(mx, c + abs(u) + abs(v))
            }
        }
        if n == 0 { mn = .zero; mx = .zero }
        mesh.parts.replaceAll([LowLevelMesh.Part(indexCount: n * 6, topology: .triangle, bounds: BoundingBox(min: mn, max: mx))])
    }
}

/// Head mesh with unshared per-face vertices (flat colour per face via palette texel; smooth normals).
@MainActor
final class HeadMesh {
    struct Vtx { var pos: SIMD3<Float>; var normal: SIMD3<Float>; var uv: SIMD2<Float> }   // stride 48
    let mesh: LowLevelMesh
    let tris: [UInt32]
    let V: Int
    private var scratchN: [SIMD3<Float>]
    static let W = 256

    static func faceColors(tris: [UInt32], rgb: [SIMD3<Float>]) -> [SIMD3<Float>] {
        (0..<(tris.count / 3)).map { (rgb[Int(tris[$0 * 3])] + rgb[Int(tris[$0 * 3 + 1])] + rgb[Int(tris[$0 * 3 + 2])]) / 3 }
    }

    init(vertexCount: Int, tris: [UInt32], cornerUV: [SIMD2<Float>]? = nil) throws {
        V = vertexCount; self.tris = tris; scratchN = [SIMD3<Float>](repeating: .zero, count: vertexCount)
        let F = tris.count / 3
        var d = LowLevelMesh.Descriptor()
        d.vertexAttributes = [.init(semantic: .position, format: .float3, offset: 0), .init(semantic: .normal, format: .float3, offset: 16),
                              .init(semantic: .uv0, format: .float2, offset: 32)]
        d.vertexLayouts = [.init(bufferIndex: 0, bufferStride: MemoryLayout<Vtx>.stride)]
        d.vertexCapacity = F * 3; d.indexCapacity = F * 3; d.indexType = .uint32
        mesh = try LowLevelMesh(descriptor: d)
        mesh.withUnsafeMutableIndices { raw in let p = raw.bindMemory(to: UInt32.self); for i in 0..<(F * 3) { p[i] = UInt32(i) } }
        let W = HeadMesh.W, rows = (F + W - 1) / W
        mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
            let p = raw.bindMemory(to: Vtx.self)
            for f in 0..<F {
                let uv = SIMD2((Float(f % W) + 0.5) / Float(W), 1 - (Float(f / W) + 0.5) / Float(rows))
                for k in 0..<3 { p[f * 3 + k].uv = cornerUV?[f * 3 + k] ?? uv }
            }
        }
    }

    func update(verts V: [SIMD3<Float>]) {
        for i in 0..<scratchN.count { scratchN[i] = .zero }
        var t = 0
        while t + 2 < tris.count {
            let a = Int(tris[t]), b = Int(tris[t + 1]), c = Int(tris[t + 2]); t += 3
            let n = simd_cross(V[b] - V[a], V[c] - V[a]); scratchN[a] += n; scratchN[b] += n; scratchN[c] += n
        }
        var mn = SIMD3<Float>(repeating: .infinity), mx = SIMD3<Float>(repeating: -.infinity)
        mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
            let p = raw.bindMemory(to: Vtx.self)
            for i in 0..<tris.count {
                let v = Int(tris[i]); p[i].pos = V[v]; p[i].normal = simd_normalize(scratchN[v] + SIMD3(0, 0, 1e-9))
                mn = simd_min(mn, V[v]); mx = simd_max(mx, V[v])
            }
        }
        mesh.parts.replaceAll([LowLevelMesh.Part(indexCount: tris.count, topology: .triangle, bounds: BoundingBox(min: mn, max: mx))])
    }
}
