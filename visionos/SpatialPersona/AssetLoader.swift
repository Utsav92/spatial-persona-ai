import Foundation
import simd

// MARK: - Manifest (docs/INTERCHANGE_SPEC.md)
struct Manifest: Codable, Identifiable, Hashable {
    struct Provenance: Codable, Hashable { var kind: String; var license: String; var consent: String }
    struct Counts: Codable, Hashable { var vertices: Int; var triangles: Int; var gaussians: Int; var points: Int }
    var id: String
    var title: String
    var fps: Double
    var frames: Int
    var counts: Counts
    var provenance: Provenance
    var notes: [String]
    var ablation: [AblationRow]?
    var staticResult: [String: Double]?
    var trainingCurve: [CurvePoint]?
    struct AblationRow: Codable, Hashable { var name: String; var psnr: Double; var ssim: Double; var temporalErr: Double }
    struct CurvePoint: Codable, Hashable { var iter: Int; var psnr: Double }
    var metricsNote: String?
}

struct GaussianBinding {
    var tri: UInt32
    var bary: SIMD3<Float>
    var off: SIMD3<Float>
    var logScale: SIMD3<Float>
    var quat: SIMD4<Float>      // w x y z
    var rgb: SIMD3<Float>
    var opacity: Float
}

struct PosedSplats {
    var centers: [SIMD3<Float>] = []
    var axisU: [SIMD3<Float>] = []
    var axisV: [SIMD3<Float>] = []
}

enum AssetError: Error { case missing(String), badMagic(String), truncated(String) }

/// A fully loaded reconstruction. Immutable after init; safe to share between scenes.
final class HeadAsset: @unchecked Sendable {
    let manifest: Manifest
    let dir: URL
    let vertexCount: Int
    let neutral: [SIMD3<Float>]
    let tris: [UInt32]
    let rgb: [SIMD3<Float>]
    let framesData: Data?                 // f16 [T][V*3]
    let blendNames: [String]
    let blendDeltas: Data?                // f16 [K][V*3]
    let binding: [GaussianBinding]
    let baked: Baked4D?
    let cornerUV: [SIMD2<Float>]?         // per triangle corner (3F), v-up, atlas-normalised
    let textureURL: URL?                  // fused multi-frame skin/eye/teeth atlas

    struct Baked4D { let N: Int; let T: Int; let fps: Float; let rgb: [SIMD3<Float>]; let opacity: [Float]; let data: Data; let frameOffset: Int; var frameBytes: Int { N * 3 * 2 * 2 + N * 4 * 2 } }

    init(dir: URL) throws {
        self.dir = dir
        let mdata = try Data(contentsOf: dir.appendingPathComponent("manifest.json"))
        let dec = JSONDecoder(); dec.keyDecodingStrategy = .convertFromSnakeCase
        manifest = try dec.decode(Manifest.self, from: mdata)

        // mesh.bin
        let m = try Data(contentsOf: dir.appendingPathComponent("mesh.bin"))
        guard m.count > 16, m.prefix(4) == Data("SPMS".utf8) else { throw AssetError.badMagic("mesh.bin") }
        let V = Int(m.u32(8)), F = Int(m.u32(12))
        vertexCount = V
        var o = 16
        neutral = m.vec3Array(at: o, count: V); o += V * 12
        var t = [UInt32](repeating: 0, count: F * 3)
        for i in 0..<(F * 3) { t[i] = m.u32(o + i * 4) }
        tris = t; o += F * 12
        rgb = m.vec3Array(at: o, count: V)

        framesData = try? Data(contentsOf: dir.appendingPathComponent("frames_verts.bin"), options: .mappedIfSafe)
        let texURL = dir.appendingPathComponent("head_texture.png")
        if let u = try? Data(contentsOf: dir.appendingPathComponent("mesh_uv.bin"), options: .mappedIfSafe), u.count == F * 3 * 8, FileManager.default.fileExists(atPath: texURL.path) {
            var arr = [SIMD2<Float>](); arr.reserveCapacity(F * 3)
            for i in 0..<(F * 3) { arr.append(SIMD2(u.f32(i * 8), u.f32(i * 8 + 4))) }
            cornerUV = arr; textureURL = texURL
        } else { cornerUV = nil; textureURL = nil }

        if let b = try? Data(contentsOf: dir.appendingPathComponent("blendshapes.bin"), options: .mappedIfSafe), b.prefix(4) == Data("SPBS".utf8) {
            let K = Int(b.u32(4))
            var names: [String] = []
            for k in 0..<K {
                let s = b.subdata(in: (12 + k * 32)..<(12 + k * 32 + 32))
                names.append(String(decoding: s.prefix(while: { $0 != 0 }), as: UTF8.self))
            }
            blendNames = names
            blendDeltas = b.subdata(in: (12 + K * 32)..<b.count)
        } else { blendNames = []; blendDeltas = nil }

        if let b = try? Data(contentsOf: dir.appendingPathComponent("binding.bin")), b.prefix(4) == Data("SPBD".utf8) {
            let N = Int(b.u32(8)); var arr: [GaussianBinding] = []; arr.reserveCapacity(N)
            var p = 12
            for _ in 0..<N {
                arr.append(GaussianBinding(tri: b.u32(p), bary: b.vec3(p + 4), off: b.vec3(p + 16), logScale: b.vec3(p + 28),
                                           quat: SIMD4(b.f32(p + 40), b.f32(p + 44), b.f32(p + 48), b.f32(p + 52)),
                                           rgb: b.vec3(p + 56), opacity: b.f32(p + 68)))
                p += 72
            }
            binding = arr
        } else { binding = [] }

        if let g = try? Data(contentsOf: dir.appendingPathComponent("gaussians_4d.spg4"), options: .mappedIfSafe), g.prefix(4) == Data("SPG4".utf8) {
            let N = Int(g.u32(8)), T = Int(g.u32(12)); let fps = g.f32(16)
            let rgb = g.vec3Array(at: 24, count: N)
            var op = [Float](repeating: 0, count: N); for i in 0..<N { op[i] = g.f32(24 + N * 12 + i * 4) }
            baked = Baked4D(N: N, T: T, fps: fps, rgb: rgb, opacity: op, data: g, frameOffset: 24 + N * 16)
        } else { baked = nil }
    }

    var frameCount: Int { max(1, manifest.frames) }

    /// Vertices for recorded frame t (f16 -> f32).
    func verts(frame t: Int) -> [SIMD3<Float>] {
        guard let d = framesData else { return neutral }
        let tt = max(0, min(manifest.frames - 1, t)); let per = vertexCount * 3 * 2
        guard (tt + 1) * per <= d.count else { return neutral }
        var out = [SIMD3<Float>](repeating: .zero, count: vertexCount)
        d.withUnsafeBytes { raw in
            let p = raw.baseAddress!.advanced(by: tt * per).assumingMemoryBound(to: Float16.self)
            for i in 0..<vertexCount { out[i] = SIMD3(Float(p[i * 3]), Float(p[i * 3 + 1]), Float(p[i * 3 + 2])) }
        }
        return out
    }

    /// Neutral + sum_k w_k * delta_k (live expression control).
    func verts(weights: [Float]) -> [SIMD3<Float>] {
        guard let d = blendDeltas else { return neutral }
        var out = neutral; let per = vertexCount * 3
        d.withUnsafeBytes { raw in
            let p = raw.baseAddress!.assumingMemoryBound(to: Float16.self)
            for (k, w) in weights.enumerated() where abs(w) > 1e-4 && (k + 1) * per * 2 <= d.count {
                let base = k * per
                for i in 0..<vertexCount { out[i] += w * SIMD3(Float(p[base + i * 3]), Float(p[base + i * 3 + 1]), Float(p[base + i * 3 + 2])) }
            }
        }
        return out
    }

    /// Pose Gaussians (or points when `asPoints`) onto the given mesh vertices. `stride` subsamples for quality tiers.
    func pose(verts V: [SIMD3<Float>], count: Int, asPoints: Bool, pointSize: Float = 0.0016) -> PosedSplats {
        var out = PosedSplats(); let n = min(count, binding.count)
        out.centers.reserveCapacity(n); out.axisU.reserveCapacity(n); out.axisV.reserveCapacity(n)
        for g in binding.prefix(n) {
            let i0 = Int(tris[Int(g.tri) * 3]), i1 = Int(tris[Int(g.tri) * 3 + 1]), i2 = Int(tris[Int(g.tri) * 3 + 2])
            let a = V[i0], b = V[i1], c = V[i2]
            let base = g.bary.x * a + g.bary.y * b + g.bary.z * c
            let e1 = simd_normalize(b - a); let nn = simd_normalize(simd_cross(b - a, c - a)); let e2 = simd_cross(nn, e1)
            let k = (simd_length(b - a) + simd_length(c - b) + simd_length(a - c)) / 3
            let R = simd_float3x3(columns: (e1, e2, nn))
            let center = base + R * (g.off * k)
            if asPoints {
                out.centers.append(base); out.axisU.append(e1 * pointSize); out.axisV.append(e2 * pointSize)
            } else {
                let q = simd_quatf(ix: g.quat.y, iy: g.quat.z, iz: g.quat.w, r: g.quat.x)
                let Rw = R * simd_float3x3(q)
                let s = SIMD3<Float>(exp(g.logScale.x), exp(g.logScale.y), exp(g.logScale.z)) * k
                out.centers.append(center); out.axisU.append(Rw.columns.0 * min(s.x * 1.0, 0.006)); out.axisV.append(Rw.columns.1 * min(s.y * 1.0, 0.006))
            }
        }
        return out
    }

    /// Baked dynamic Gaussians for frame t.
    func bakedSplats(frame t: Int, count: Int) -> PosedSplats? {
        guard let b = baked else { return nil }
        let tt = max(0, min(b.T - 1, t)); let n = min(count, b.N)
        var out = PosedSplats(); out.centers.reserveCapacity(n); out.axisU.reserveCapacity(n); out.axisV.reserveCapacity(n)
        b.data.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: b.frameOffset + tt * b.frameBytes)
            let means = base.assumingMemoryBound(to: Float16.self)
            let scales = base.advanced(by: b.N * 3 * 2).assumingMemoryBound(to: Float16.self)
            let quats = base.advanced(by: b.N * 3 * 2 * 2).assumingMemoryBound(to: Float16.self)
            for i in 0..<n {
                let q = simd_quatf(ix: Float(quats[i * 4 + 1]), iy: Float(quats[i * 4 + 2]), iz: Float(quats[i * 4 + 3]), r: Float(quats[i * 4]))
                let R = simd_float3x3(simd_normalize(q))
                out.centers.append(SIMD3(Float(means[i * 3]), Float(means[i * 3 + 1]), Float(means[i * 3 + 2])))
                out.axisU.append(R.columns.0 * min(Float(scales[i * 3]), 0.006)); out.axisV.append(R.columns.1 * min(Float(scales[i * 3 + 1]), 0.006))
            }
        }
        return out
    }
}

extension Data {
    func u32(_ o: Int) -> UInt32 { withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: UInt32.self) } }
    func f32(_ o: Int) -> Float { withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: Float.self) } }
    func vec3(_ o: Int) -> SIMD3<Float> { SIMD3(f32(o), f32(o + 4), f32(o + 8)) }
    func vec3Array(at o: Int, count: Int) -> [SIMD3<Float>] { (0..<count).map { vec3(o + $0 * 12) } }
}

enum AssetLibrary {
    /// Bundled sample reconstructions + anything imported to Documents/assets.
    static func discover() -> [URL] {
        var urls: [URL] = []
        let fm = FileManager.default
        if let root = Bundle.main.url(forResource: "SampleAssets", withExtension: nil),
           let items = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) { urls += items }
        if let doc = fm.urls(for: .documentDirectory, in: .userDomainMask).first?.appendingPathComponent("assets"),
           let items = try? fm.contentsOfDirectory(at: doc, includingPropertiesForKeys: nil) { urls += items }
        return urls.filter { fm.fileExists(atPath: $0.appendingPathComponent("manifest.json").path) }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
}
