import SwiftUI
import RealityKit

struct ImmersiveView: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        RealityView { content in
            guard let asset = model.selected else { return }
            let env = model.environment
            let world = Entity(); world.name = "world"; content.add(world)
            var avatars: [AvatarController] = []

            @MainActor func makeAvatar(rep: Representation?, at p: SIMD3<Float>, follower: Bool, interactive: Bool) async -> AvatarController {
                let c = AvatarController(asset: asset); c.fixedRep = rep; c.follower = follower
                await c.build(); c.root.position = p
                if interactive {
                    c.root.components.set(InputTargetComponent())
                    c.root.components.set(CollisionComponent(shapes: [.generateBox(size: [0.32, 0.38, 0.32]).offsetBy(translation: [0, 0.22, 0.06])]))
                }
                world.addChild(c.root); avatars.append(c); return c
            }

            switch env {
            case .mixed:
                _ = await makeAvatar(rep: nil, at: [0, 1.15, -1.0], follower: false, interactive: true)
            case .blackStudio:
                var black = UnlitMaterial(color: .black)
                black.faceCulling = .front
                let dome = ModelEntity(mesh: .generateSphere(radius: 15), materials: [black]); world.addChild(dome)
                let floor = ModelEntity(mesh: .generateCylinder(height: 0.01, radius: 1.2), materials: [SimpleMaterial(color: .init(white: 0.04, alpha: 1), roughness: 0.2, isMetallic: true)])
                floor.position = [0, 0.0, -1.2]; world.addChild(floor)
                let key = Entity(); key.components.set(SpotLightComponent(color: .white, intensity: 90_000, innerAngleInDegrees: 20, outerAngleInDegrees: 55, attenuationRadius: 6))
                key.position = [0.8, 2.2, -0.2]; key.look(at: [0, 1.3, -1.2], from: key.position, relativeTo: nil); world.addChild(key)
                let rim = Entity(); rim.components.set(SpotLightComponent(color: .init(red: 0.6, green: 0.75, blue: 1, alpha: 1), intensity: 60_000, innerAngleInDegrees: 20, outerAngleInDegrees: 60, attenuationRadius: 6))
                rim.position = [-1.0, 2.0, -2.6]; rim.look(at: [0, 1.3, -1.2], from: rim.position, relativeTo: nil); world.addChild(rim)
                _ = await makeAvatar(rep: nil, at: [0, 1.15, -1.2], follower: false, interactive: true)
            case .lab:
                let reps: [Representation] = [.mesh, .points, .gaussians, .baked4D]
                var x: Float = -0.75
                // station 0: original input as a floating photo
                if let img = UIImage(contentsOfFile: asset.dir.appendingPathComponent("input_frame.jpg").path), let cg = img.cgImage,
                   let tex = try? await TextureResource(image: cg, options: .init(semantic: .color)) {
                    var m = UnlitMaterial(); m.color = .init(tint: .white, texture: .init(tex))
                    let aspect = Float(img.size.width / img.size.height)
                    let q = ModelEntity(mesh: .generatePlane(width: 0.32 * aspect, height: 0.32), materials: [m]); q.position = [x - 0.3, 1.38, -1.4]; world.addChild(q)
                }
                var first = true
                for r in reps { _ = await makeAvatar(rep: r, at: [x + 0.55, 1.15, -1.4], follower: !first, interactive: false); first = false; x += 0.45 }
            case .telepresence:
                let floor = ModelEntity(mesh: .generatePlane(width: 8, depth: 8), materials: [SimpleMaterial(color: .init(white: 0.18, alpha: 1), isMetallic: false)]); floor.position = [0, 0, -1.5]; world.addChild(floor)
                let table = ModelEntity(mesh: .generateBox(width: 1.4, height: 0.04, depth: 0.7), materials: [SimpleMaterial(color: .brown, isMetallic: false)]); table.position = [0, 0.74, -1.0]; world.addChild(table)
                let a = await makeAvatar(rep: nil, at: [0, 1.0, -1.45], follower: false, interactive: true); a.root.scale = SIMD3(repeating: 1.0)
            }
            if let first = avatars.first {
                _ = content.subscribe(to: SceneEvents.Update.self) { ev in
                    first.tick(dt: ev.deltaTime, state: model)
                    for a in avatars.dropFirst() { a.tick(dt: 0, state: model) }
                }
            }
        }
        .gesture(DragGesture().targetedToAnyEntity().onChanged { v in
            if let p = v.entity.parent { v.entity.position = v.convert(v.location3D, from: .local, to: p) }
        })
        .gesture(MagnifyGesture().targetedToAnyEntity().onChanged { v in
            v.entity.scale = SIMD3(repeating: Float(max(0.3, min(4, v.magnification))))
        })
        .gesture(RotateGesture3D().targetedToAnyEntity().onChanged { v in
            let q = v.rotation.quaternion; v.entity.orientation = simd_quatf(ix: Float(q.imag.x), iy: Float(q.imag.y), iz: Float(q.imag.z), r: Float(q.real))
        })
        .gesture(SpatialTapGesture().targetedToAnyEntity().onEnded { _ in model.playing.toggle() })
        .id(model.environment)
        .id(model.selected?.manifest.id ?? "")
    }
}
