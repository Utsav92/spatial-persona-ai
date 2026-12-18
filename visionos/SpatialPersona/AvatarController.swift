import RealityKit
import SwiftUI
import simd

/// Builds and animates the avatar for one RealityView. Several controllers can share one `HeadAsset`.
@MainActor
final class AvatarController {
    let root = Entity()
    private let asset: HeadAsset
    private var head: HeadMesh?
    private var pts: SplatMesh?, gau: SplatMesh?, bak: SplatMesh?
    private var headE = ModelEntity(), ptsE = ModelEntity(), gauE = ModelEntity(), bakE = ModelEntity()
    private var ready = false
    private var clock: Double = 0
    private var lastBudget = -1
    var fixedRep: Representation?
    var assetRef: HeadAsset?                 // used by scripted scenes
    var weightsOverride: [Float]?            // scripted blendshape weights (lip sync); skips re-posing when unchanged
    private var lastOverride: [Float]?
    var assembly: Assembly?
    var partEntities: [Entity] { [headE, ptsE, gauE, bakE] }
    var follower = false
    var withHair = false                      // procedural hair accessory (hair.bin in the asset dir), demo only

    init(asset: HeadAsset) { self.asset = asset; root.name = "avatar" }

    func build() async {
        do {
            let hm = try HeadMesh(vertexCount: asset.vertexCount, tris: asset.tris, cornerUV: asset.cornerUV); head = hm
            hm.update(verts: asset.neutral)
            if let turl = asset.textureURL {
                // Fused multi-frame atlas + smooth normals, lit PBR skin (no metal, soft specular).
                let tex = try await TextureResource(contentsOf: turl, options: .init(semantic: .color))
                var skin = PhysicallyBasedMaterial()
                skin.baseColor = .init(tint: .white, texture: .init(tex))
                skin.metallic = 0.0; skin.roughness = 0.62; skin.specular = 0.35; skin.clearcoat = 0.0
                headE.model = ModelComponent(mesh: try await MeshResource(from: hm.mesh), materials: [skin])
            } else {
                let headTex = try SplatMesh(capacity: asset.tris.count / 3).makePalette(colors: HeadMesh.faceColors(tris: asset.tris, rgb: asset.rgb))
                var pbr = UnlitMaterial(); pbr.color = .init(tint: .white, texture: .init(headTex))
                headE.model = ModelComponent(mesh: try await MeshResource(from: hm.mesh), materials: [pbr])
            }

            let n = asset.binding.count
            if n > 0 {
                let p = try SplatMesh(capacity: n); pts = p
                let pt = try p.makePalette(colors: asset.binding.map { $0.rgb }); p.setUVs(count: n)
                ptsTex = pt
                var um = UnlitMaterial(); um.color = .init(tint: .white, texture: .init(pt))
                ptsE.model = ModelComponent(mesh: try await p.makeResource(), materials: [um])
                let g = try SplatMesh(capacity: n); gau = g
                let gt = try g.makePalette(colors: asset.binding.map { $0.rgb }); g.setUVs(count: n)
                var gm = UnlitMaterial(); gm.color = .init(tint: .white, texture: .init(gt))
                gauE.model = ModelComponent(mesh: try await g.makeResource(), materials: [gm])
            }
            if let b = asset.baked {
                let s = try SplatMesh(capacity: b.N); bak = s
                let bt = try s.makePalette(colors: b.rgb); s.setUVs(count: b.N)
                var m = UnlitMaterial(); m.color = .init(tint: .white, texture: .init(bt))
                bakE.model = ModelComponent(mesh: try await s.makeResource(), materials: [m])
            }
            if withHair, let h = try? await Self.hairEntity(dir: asset.dir) { root.addChild(h) }
            for e in [headE, ptsE, gauE, bakE] { root.addChild(e) }
            ready = true
        } catch { print("Avatar build failed: \(error)") }
    }

    /// Loads hair.bin written by scripts/make_hair.py: SPHR, V, I, rgb+rough, pos, nrm, uv, idx.
    static func hairEntity(dir: URL) async throws -> ModelEntity? {
        guard let d = try? Data(contentsOf: dir.appendingPathComponent("hair.bin")), d.prefix(4) == Data("SPHR".utf8) else { return nil }
        let V = Int(d.u32(4)), I = Int(d.u32(8))
        func f(_ o: Int) -> Float { d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: Float.self) } }
        let col = SIMD3<Float>(f(12), f(16), f(20)), rough = f(24)
        var o = 28
        let pos = d.vec3Array(at: o, count: V); o += V * 12
        let nrm = d.vec3Array(at: o, count: V); o += V * 12
        var uv = [SIMD2<Float>](); uv.reserveCapacity(V)
        for i in 0..<V { uv.append([f(o + i * 8), 1 - f(o + i * 8 + 4)]) }; o += V * 8
        var idx = [UInt32](); idx.reserveCapacity(I)
        for i in 0..<I { idx.append(d.u32(o + i * 4)) }
        var md = MeshDescriptor(name: "hair")
        md.positions = MeshBuffer(pos); md.normals = MeshBuffer(nrm); md.textureCoordinates = MeshBuffer(uv)
        md.primitives = .triangles(idx)
        var m = PhysicallyBasedMaterial()
        m.baseColor = .init(tint: .init(red: CGFloat(col.x), green: CGFloat(col.y), blue: CGFloat(col.z), alpha: 1))
        if let tex = try? await TextureResource(contentsOf: dir.appendingPathComponent("hair_streaks.png"), options: .init(semantic: .color)) {
            m.baseColor = .init(tint: .init(red: CGFloat(col.x) * 1.6, green: CGFloat(col.y) * 1.6, blue: CGFloat(col.z) * 1.6, alpha: 1), texture: .init(tex))
        }
        m.roughness = .init(floatLiteral: rough); m.metallic = .init(floatLiteral: 0); m.specular = .init(floatLiteral: 0.5); m.faceCulling = .none
        let e = ModelEntity(mesh: try await MeshResource(from: [md]), materials: [m]); e.name = "hair"; return e
    }

    /// Advance clock and refresh geometry. `state` is read each tick.
    func tick(dt: Double, state: AppModel) {
        guard ready else { return }
        if follower { /* shares state.frame with the master controller */ }
        else if state.playing && !state.liveExpression {
            clock += dt * state.speed
            state.frame = clock * asset.manifest.fps
            if state.frame >= Double(asset.frameCount) { clock = 0; state.frame = 0 }
        } else if !state.liveExpression { clock = state.frame / asset.manifest.fps }
        let f = Int(state.frame) % asset.frameCount
        if let w = weightsOverride, w == lastOverride { return }
        let V = weightsOverride.map { lastOverride = $0; return asset.verts(weights: $0) } ?? (state.liveExpression ? asset.verts(weights: state.weights) : asset.verts(frame: f))
        let budget = min(state.quality.budget, asset.binding.count)
        let rep = fixedRep ?? state.representation
        let showAll = rep == .all
        headE.isEnabled = rep == .mesh || showAll
        ptsE.isEnabled = rep == .points || showAll
        gauE.isEnabled = rep == .gaussians || showAll
        bakE.isEnabled = (rep == .baked4D || showAll) && bak != nil && !state.liveExpression
        let sp: Float = showAll ? 0.17 : 0
        if let a = assembly {
            a.setRest(headE, [-1.5 * sp, 0, 0]); a.setRest(ptsE, [-0.5 * sp, 0, 0]); a.setRest(gauE, [0.5 * sp, 0, 0]); a.setRest(bakE, [1.5 * sp, 0, 0])
        } else { headE.position = [-1.5 * sp, 0, 0]; ptsE.position = [-0.5 * sp, 0, 0]; gauE.position = [0.5 * sp, 0, 0]; bakE.position = [1.5 * sp, 0, 0] }
        if headE.isEnabled { head?.update(verts: V) }
        if ptsE.isEnabled { applyPointStyle(state) }
        if ptsE.isEnabled { pts?.update(asset.pose(verts: V, count: budget, asPoints: true, pointSize: state.pointSize)) }
        if gauE.isEnabled { gau?.update(asset.pose(verts: V, count: budget, asPoints: false)) }
        if bakE.isEnabled, let s = asset.bakedSplats(frame: f, count: budget) { bak?.update(s) }
        assembly?.update(state, explode: showAll)
    }

    private var ptsTex: TextureResource?
    private var lastStyle: [Float] = []
    /// Opacity + colour-tint controls for the point cloud (material tint multiplies the observed-colour palette; alpha blending for opacity).
    private func applyPointStyle(_ st: AppModel) {
        let key = [st.pointOpacity, st.pointHue, st.pointTintAmount]
        guard key != lastStyle, let tex = ptsTex else { return }
        lastStyle = key
        let tint = UIColor(hue: CGFloat(st.pointHue), saturation: 0.85, brightness: 1, alpha: 1)
        var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0; tint.getRed(&r, green: &g, blue: &b, alpha: &a)
        let k = CGFloat(st.pointTintAmount)
        let c = UIColor(red: 1 - k + k * r, green: 1 - k + k * g, blue: 1 - k + k * b, alpha: CGFloat(st.pointOpacity))
        var m = UnlitMaterial(); m.color = .init(tint: c, texture: .init(tex))
        if st.pointOpacity < 0.999 { m.blending = .transparent(opacity: .init(floatLiteral: 1.0)) }
        ptsE.model?.materials = [m]
    }
}
