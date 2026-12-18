import SwiftUI
import CompositorServices
import ARKit
import Metal
import simd

/// Immersive space that renders Gaussians with the custom Metal renderer through Compositor Services.
/// STATUS: compiles; run only in the simulator (no device). Foveation is disabled for simplicity.
struct SplatLayerConfiguration: CompositorLayerConfiguration {
    func makeConfiguration(capabilities: LayerRenderer.Capabilities, configuration: inout LayerRenderer.Configuration) {
        configuration.colorFormat = .rgba16Float
        configuration.depthFormat = .depth32Float
        configuration.isFoveationEnabled = false
        let layouts = capabilities.supportedLayouts(options: [])
        configuration.layout = layouts.contains(.layered) ? .layered : .dedicated
    }
}

@MainActor
final class SplatRenderLoop {
    let layerRenderer: LayerRenderer
    let model: AppModel
    init(layerRenderer: LayerRenderer, model: AppModel) { self.layerRenderer = layerRenderer; self.model = model }

    func run() async {
        print("[splat] loop start; selected=\(model.selected?.manifest.id ?? "nil") baked=\(model.selected?.baked != nil)")
        guard let device = MTLCreateSystemDefaultDevice(), let baked = model.selected?.baked else { print("[splat] no device/baked"); return }
        guard let renderer = try? SplatRenderer(device: device, colorFormat: .rgba16Float),
              let set = try? GaussianSet(spg4: baked.data, device: device) else { return }
        var budget = AdaptiveBudget(tier: .high); budget.setCeiling(min(set.count, budget.tier.gaussianBudget))
        let session = ARKitSession(); let world = WorldTrackingProvider()
        try? await session.run([world])
        let start = CACurrentMediaTime()
        // Avatar model -> world: placed on the first valid device anchor, 1.2 m ahead of the user at eye level, face (+z) towards the user.
        var modelToWorld = matrix_identity_float4x4
        var placed = false
        print("[splat] renderer+set ready; waiting for running")
        layerRenderer.waitUntilRunning()
        var n = 0
        while true {
            switch layerRenderer.state {
            case .paused: layerRenderer.waitUntilRunning(); continue
            case .invalidated: return
            default: break
            }
            guard let frame = layerRenderer.queryNextFrame() else { continue }
            frame.startUpdate(); frame.endUpdate()
            guard let timing = frame.predictTiming() else { continue }
            LayerRenderer.Clock().wait(until: timing.optimalInputTime)
            frame.startSubmission()
            guard let drawable = frame.queryDrawable() else { frame.endSubmission(); continue }
            let t = drawable.frameTiming.presentationTime
            let dur = LayerRenderer.Clock.Instant.epoch.duration(to: t)
            let anchor = world.queryDeviceAnchor(atTimestamp: Double(dur.components.seconds) + Double(dur.components.attoseconds) / 1e18)
            if let a = anchor { drawable.deviceAnchor = a }
            let deviceFromWorld = (anchor?.originFromAnchorTransform ?? matrix_identity_float4x4)
            if !placed {
                let pos = SIMD3<Float>(deviceFromWorld.columns.3.x, deviceFromWorld.columns.3.y, deviceFromWorld.columns.3.z)
                var fwd = -SIMD3<Float>(deviceFromWorld.columns.2.x, 0, deviceFromWorld.columns.2.z)
                fwd = simd_length(fwd) > 1e-3 ? simd_normalize(fwd) : SIMD3(0, 0, -1)
                let th = atan2(-fwd.x, -fwd.z)                               // rotate model +z onto -fwd
                let c = cos(th), sn = sin(th)
                modelToWorld = simd_float4x4(columns: (SIMD4(c, 0, -sn, 0), SIMD4(0, 1, 0, 0), SIMD4(sn, 0, c, 0), SIMD4(0, 0, 0, 1)))
                let headCentre = modelToWorld * SIMD4<Float>(0, 0.25, 0.07, 1)   // rotated head centre (about model origin)
                let right = SIMD3<Float>(-fwd.z, 0, fwd.x)
                let target = pos + fwd * 1.2 + right * Float(UserDefaults.standard.double(forKey: "splatoffset"))
                modelToWorld.columns.3 = SIMD4(target.x - headCentre.x, target.y - headCentre.y, target.z - headCentre.z, 1)
                placed = true
            }

            var views: [SplatView] = []; var targets: [RenderTarget] = []
            for i in 0..<drawable.views.count {
                let v = drawable.views[i]
                let vp = v.textureMap.viewport
                let eyeToWorld = deviceFromWorld * v.transform                    // eye -> world (GL-style: -z forward, y up)
                let flip = simd_float4x4(diagonal: SIMD4(1, -1, -1, 1))            // GL camera -> OpenCV camera
                let camFromWorld = flip * eyeToWorld.inverse
                let P = drawable.computeProjection(viewIndex: i)
                let W = Float(vp.width), H = Float(vp.height)
                // intrinsics from the (possibly asymmetric) Compositor projection; see derivation in docs/METAL_RENDERER.md
                let fx = P.columns.0[0] * W / 2, cx = (1 - P.columns.2[0]) * W / 2
                let fy = P.columns.1[1] * H / 2, cy = (1 + P.columns.2[1]) * H / 2
                views.append(SplatView(worldToCamera: camFromWorld * modelToWorld, fx: fx, fy: fy, cx: cx, cy: cy, width: Int(vp.width), height: Int(vp.height)))
                targets.append(RenderTarget(texture: drawable.colorTextures[0], slice: v.textureMap.sliceIndex))
            }
            n += 1; if n % 90 == 1 { print("[splat] frame \(n) views=\(views.count) \(views.first.map { "\($0.width)x\($0.height) fx=\($0.fx) cx=\($0.cx) cy=\($0.cy)" } ?? "") anchor=\(anchor != nil) tex=\(drawable.colorTextures[0].width)x\(drawable.colorTextures[0].height) type=\(drawable.colorTextures[0].textureType.rawValue) arr=\(drawable.colorTextures[0].arrayLength) slice=\(drawable.views[0].textureMap.sliceIndex) vp=\(drawable.views[0].textureMap.viewport) fmt=\(drawable.colorTextures[0].pixelFormat.rawValue) eyeY=\((deviceFromWorld * drawable.views[0].transform).columns.3.y) vis=\(renderer.lastVisible)") }
            let fi = Int((CACurrentMediaTime() - start) * Double(set.fps) * model.speed) % max(1, set.frames)
            let dbg = UserDefaults.standard.bool(forKey: "splatdebug")
            let cb = renderer.encode(set: set, frame: fi, views: views, targets: targets, activeCount: budget.current, clear: dbg ? MTLClearColorMake(0, 0, 0.5, 1) : MTLClearColorMake(0, 0, 0, 0)) { ms in
                Task { @MainActor in budget.update(gpuMs: ms) }
            }
            drawable.encodePresent(commandBuffer: cb)
            cb.commit()
            frame.endSubmission()
        }
    }
}
