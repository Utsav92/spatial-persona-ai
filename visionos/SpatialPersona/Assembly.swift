import RealityKit
import SwiftUI
import simd

/// One manipulable hierarchy used by both the avatar and the product (AirPods) scenes.
///
///     rig            <- ManipulationComponent when the assembly is CLOSED (whole object moves/rotates/scales together)
///      ├ lightRig    <- image-based light + key light
///      └ content     <- ClippingComponent (section plane) + ImageBasedLightReceiver
///          ├ part A  <- ManipulationComponent when the assembly is OPEN (each part moves on its own)
///          ├ part B
///          └ ...
///
/// Auto-expansion (as in Apple's WWDC26 "Collaborate on structured 3D models"): one tap opens the assembly. The expansion axis is chosen from the parts' volume-weighted
/// position variance (largest spread wins; y for AirPods Pro), parts are ranked along it and eased apart. No manual direction is chosen.
/// Parts keep their own manipulation offset because expansion is applied as an incremental delta, not an absolute position.
@MainActor
final class Assembly: TransformSource {
    let rig = Entity(), content = Entity()
    let light = LightRig()
    private(set) var parts: [Entity] = []
    private var rest: [ObjectIdentifier: SIMD3<Float>] = [:]
    private var scales: [ObjectIdentifier: SIMD3<Float>] = [:]
    private var dir: [ObjectIdentifier: SIMD3<Float>] = [:]
    private var applied: [ObjectIdentifier: SIMD3<Float>] = [:]
    private var partCollision: [ObjectIdentifier: SIMD3<Float>] = [:]
    var explodeDistance: Float = 0.1
    var zoomForFullExpansion: Float = 3.0           // rig scale at which expansion = 1
    var allowExplode = true
    /// Optional articulated motion driven by expansion (e.g. the AirPods lid hinge): angle in radians for a part at expansion e.
    var articulation: [(part: Entity, axis: SIMD3<Float>, maxAngle: Float, from: Float, to: Float)] = []
    private var artApplied: [ObjectIdentifier: Float] = [:]
    private(set) var expansion: Float = 0
    private var opened: Bool?
    private var active = Set<ObjectIdentifier>()
    private var tick = 0
    private var rigBox: (SIMD3<Float>, SIMD3<Float>)?
    private var receiverSet = false
    private let clipPlane = ModelEntity()
    private var contentBounds = BoundingBox(min: [-0.2, -0.2, -0.2], max: [0.2, 0.2, 0.2])

    init() {
        rig.name = "rig"; content.name = "content"
        rig.addChild(content); rig.addChild(light.entity); rig.addChild(clipPlane); clipPlane.isEnabled = false
        var pm = UnlitMaterial(color: UIColor(red: 0.25, green: 0.85, blue: 1.0, alpha: 0.5)); pm.blending = .transparent(opacity: .init(floatLiteral: 0.5))
        clipPlane.model = ModelComponent(mesh: .generateBox(size: [1, 1, 1]), materials: [pm])
    }

    func add(_ part: Entity, rest r: SIMD3<Float> = .zero, direction d: SIMD3<Float> = .zero) {
        part.position = r
        content.addChild(part); parts.append(part)
        let k = ObjectIdentifier(part); rest[k] = r; dir[k] = d; applied[k] = r; scales[k] = part.scale
    }
    /// Register a part that is already parented elsewhere inside `content` (e.g. under a fit-scaled avatar root).
    func adopt(_ part: Entity, name: String, rest r: SIMD3<Float> = .zero, direction d: SIMD3<Float> = .zero) {
        part.name = name; parts.append(part)
        let k = ObjectIdentifier(part); rest[k] = r; dir[k] = d; applied[k] = part.position
    }
    func setRest(_ part: Entity, _ r: SIMD3<Float>) { rest[ObjectIdentifier(part)] = r }
    func setDirection(_ part: Entity, _ d: SIMD3<Float>) { dir[ObjectIdentifier(part)] = d }

    /// Hook up manipulation events so remote state is not applied while the user is dragging.
    func began(_ e: Entity) { active.insert(ObjectIdentifier(e)) }
    func ended(_ e: Entity) { active.remove(ObjectIdentifier(e)) }

    // MARK: per frame
    func update(_ m: AppModel, explode canExplode: Bool = true) {
        tick += 1
        // lighting
        light.update(preset: m.lighting, intensity: m.lightIntensity, yaw: m.lightYaw)
        if !receiverSet, light.iblEntity.components[ImageBasedLightComponent.self] != nil {
            content.components.set(ImageBasedLightReceiverComponent(imageBasedLight: light.iblEntity)); receiverSet = true
        }
        // manipulation mode (hierarchy)
        if opened != m.assemblyOpen { setOpen(m.assemblyOpen) }
        // expansion: animates toward the Open/Close target (autoExpand) or follows the slider
        let target: Float = m.autoExpand ? m.expansionTarget : m.expansion
        let step: Float = 0.045
        if abs(target - expansion) < step { expansion = target } else { expansion += (target > expansion ? 1 : -1) * step }
        if m.autoExpand, abs(m.expansion - expansion) > 0.002 { m.expansion = expansion }
        let eRaw = (allowExplode && canExplode) ? expansion : 0
        let e = eRaw * eRaw * (3 - 2 * eRaw)                  // ease in/out
        for p in parts {
            let k = ObjectIdentifier(p); if active.contains(k) { continue }
            let t = (rest[k] ?? .zero) + (dir[k] ?? .zero) * explodeDistance * e
            p.position += t - (applied[k] ?? .zero); applied[k] = t
        }
        for a in articulation {
            let k = ObjectIdentifier(a.part); if active.contains(k) { continue }
            let lid = max(0, min(1, m.lidOpen)); let u = lid; let ang = a.maxAngle * (u * u * (3 - 2 * u))
            let d = ang - (artApplied[k] ?? 0)
            if abs(d) > 1e-5 { a.part.orientation = simd_quatf(angle: d, axis: a.axis) * a.part.orientation; artApplied[k] = ang }
        }
        // section plane
        if tick % 20 == 1 || m.clipEnabled { refreshBounds(pad: explodeDistance * 2.2) }
        applyClip(m)
        if tick % 30 == 2 { refreshCollision() }
    }

    private func refreshBounds(pad: Float) {
        let b = content.visualBounds(recursive: true, relativeTo: content, excludeInactive: true)
        if b.extents.x > 1e-4, b.extents.y > 1e-4, b.extents.z > 1e-4 { contentBounds = BoundingBox(min: b.min - pad, max: b.max + pad) }
    }

    private func applyClip(_ m: AppModel) {
        guard #available(visionOS 27.0, *) else { return }
        applyClip27(m)
    }
    @available(visionOS 27.0, *)
    private func applyClip27(_ m: AppModel) {
        guard m.clipEnabled else { clipPlane.isEnabled = false; if content.components[ClippingComponent.self] != nil { content.components[ClippingComponent.self] = nil }; return }
        var lo = contentBounds.min, hi = contentBounds.max
        let a = max(0, min(2, m.clipAxis)), t = max(0.02, min(0.999, m.clipPos))
        let cut = lo[a] + (hi[a] - lo[a]) * t
        if m.clipFlip { lo[a] = cut } else { hi[a] = cut }
        // visible cutting plane at the clip position (content space -> rig space)
        var cmin = contentBounds.min, cmax = contentBounds.max; cmin[a] = cut; cmax[a] = cut
        let sc = content.scale, ce = (cmin + cmax) / 2, ex = cmax - cmin
        clipPlane.isEnabled = true; clipPlane.position = content.position + ce * sc
        var size = ex * sc; size[a] = 0.0015; clipPlane.scale = size
        var c = ClippingComponent(bounds: BoundingBox(min: lo, max: hi))
        c.shouldClipChildren = true; c.shouldClipSelf = true
        c.featheredEdge = ClippingComponent.FeatheredEdge(symmetricEdgeInset: [0.002, 0.002, 0.002], falloff: .linear)
        content.components.set(c)
    }

    // MARK: hierarchy mode (user's openAssembly / closeAssembly pattern, using ManipulationComponent.configureEntity)
    private func setOpen(_ open: Bool) { opened = open; open ? openAssembly() : closeAssembly() }

    func openAssembly() {
        rig.components[ManipulationComponent.self] = nil
        rig.components[InputTargetComponent.self] = nil
        rig.components[CollisionComponent.self] = nil
        for child in parts { configure(child, shapes: shape(for: child)) }
    }
    func closeAssembly() {
        for child in parts {
            child.components[ManipulationComponent.self] = nil
            child.components[InputTargetComponent.self] = nil
            child.components[CollisionComponent.self] = nil
        }
        configure(rig, shapes: wholeShape())
    }

    private func configure(_ e: Entity, shapes: [ShapeResource]) {
        ManipulationComponent.configureEntity(e, allowedInputTypes: .all, collisionShapes: shapes)
        var man = e.components[ManipulationComponent.self] ?? ManipulationComponent()
        man.releaseBehavior = .stay
        man.dynamics.scalingBehavior = .unconstrained
        man.dynamics.translationBehavior = .unconstrained
        man.dynamics.primaryRotationBehavior = .unconstrained
        man.dynamics.secondaryRotationBehavior = .unconstrained
        e.components.set(man)
    }

    private func wholeShape() -> [ShapeResource] {
        let b = rigBounds(); return [ShapeResource.generateBox(size: b.1).offsetBy(translation: b.0)]
    }
    private func rigBounds() -> (SIMD3<Float>, SIMD3<Float>) {
        let b = content.visualBounds(recursive: true, relativeTo: rig, excludeInactive: true)
        if b.extents.x > 1e-4, b.extents.y > 1e-4 { return (b.center, b.extents + explodeDistance * 2) }
        return ([0, 0.1, 0], [0.4, 0.4, 0.4])
    }
    private func shape(for p: Entity) -> [ShapeResource] {
        let b = p.visualBounds(recursive: true, relativeTo: p, excludeInactive: false)
        let ext = b.extents.x > 1e-4 ? b.extents : SIMD3<Float>(0.12, 0.2, 0.12)
        let c = b.extents.x > 1e-4 ? b.center : SIMD3<Float>(0, 0.2, 0.05)
        partCollision[ObjectIdentifier(p)] = ext
        return [ShapeResource.generateBox(size: ext).offsetBy(translation: c)]
    }
    /// Collision follows the visible geometry (expansion and avatar fit-scaling change it).
    private func refreshCollision() {
        guard let o = opened else { return }
        if o {
            for p in parts where !active.contains(ObjectIdentifier(p)) && p.isEnabled { p.components.set(CollisionComponent(shapes: shape(for: p))) }
        } else if !active.contains(ObjectIdentifier(rig)) {
            let b = rigBounds(); let key = (b.0, b.1)
            if rigBox == nil || simd_distance(rigBox!.1, key.1) > 0.01 || simd_distance(rigBox!.0, key.0) > 0.01 {
                rig.components.set(CollisionComponent(shapes: wholeShape())); rigBox = key
            }
        }
    }

    /// Apple's autoexpansion recipe: weight each sub-assembly by its bounding-box volume, compute the weighted position variance along x/y/z, expand along the largest.
    /// Parts are ranked along that axis (ties within `tol` share a rank) and spread by `gap` per rank.  Returns the chosen axis and the per-axis variances.
    @discardableResult
    func configureAutoExpansion(gap: Float, tol: Float = 0.003, forceAxis: Int? = nil, order: [String]? = nil) -> (axis: Int, variance: SIMD3<Float>) {
        var vol: [Float] = [], ctr: [SIMD3<Float>] = []
        for p in parts {
            let b = p.visualBounds(recursive: true, relativeTo: content)
            vol.append(max(1e-12, b.extents.x * b.extents.y * b.extents.z)); ctr.append(b.center)
        }
        let wsum = vol.reduce(0, +); var mean = SIMD3<Float>.zero
        for (v, c) in zip(vol, ctr) { mean += c * v / wsum }
        var variance = SIMD3<Float>.zero
        for (v, c) in zip(vol, ctr) { let d = c - mean; variance += d * d * v / wsum }
        let axis = forceAxis ?? (variance.x >= variance.y && variance.x >= variance.z ? 0 : (variance.y >= variance.z ? 1 : 2))
        let sorted = ctr.indices.sorted { ctr[$0][axis] < ctr[$1][axis] }
        var rank = [Int](repeating: 0, count: parts.count); var r = 0; var last = -Float.infinity
        for i in sorted { if ctr[i][axis] - last > tol { r += 1 }; last = ctr[i][axis]; rank[i] = r }
        if let order {   // explicit stacking order (layer names, bottom to top); unnamed parts keep their positional rank
            for (k, n) in order.enumerated() { if let i = parts.firstIndex(where: { $0.name == n }) { rank[i] = k + 1 } }
            r = order.count
        }
        let mid = Float(r + 1) / 2
        for (i, p) in parts.enumerated() {
            var d = SIMD3<Float>.zero; d[axis] = Float(rank[i]) - mid; dir[ObjectIdentifier(p)] = d
        }
        explodeDistance = gap; expandAxis = axis
        return (axis, variance)
    }
    private(set) var expandAxis = 1

    func resetTransforms() {
        rig.transform = Transform(); active.removeAll(); expansion = 0
        for p in parts { let k = ObjectIdentifier(p); p.position = rest[k] ?? .zero; p.orientation = simd_quatf(); p.scale = scales[k] ?? [1, 1, 1]; applied[k] = rest[k] ?? .zero; artApplied[k] = 0 }
    }

    // MARK: sync (TransformSource)
    private func flat(_ e: Entity) -> [Float] { let m = e.transform.matrix; return (0..<4).flatMap { c in (0..<4).map { m[c][$0] } } }
    private func matrix(_ f: [Float]) -> simd_float4x4 {
        let c = (0..<4).map { SIMD4<Float>(f[$0 * 4], f[$0 * 4 + 1], f[$0 * 4 + 2], f[$0 * 4 + 3]) }
        return simd_float4x4(columns: (c[0], c[1], c[2], c[3]))
    }
    func exportTransforms() -> [String: [Float]] {
        var d = ["rig": flat(rig)]; for p in parts { d[p.name] = flat(p) }; return d
    }
    func applyTransforms(_ t: [String: [Float]]) {
        if let r = t["rig"], r.count == 16, !active.contains(ObjectIdentifier(rig)) { rig.transform = Transform(matrix: matrix(r)) }
        for p in parts {
            let k = ObjectIdentifier(p)
            guard let f = t[p.name], f.count == 16, !active.contains(k) else { continue }
            p.transform = Transform(matrix: matrix(f))
            applied[k] = (rest[k] ?? .zero) + (dir[k] ?? .zero) * explodeDistance * expansion       // remote transform already contains the offset
        }
    }
}
