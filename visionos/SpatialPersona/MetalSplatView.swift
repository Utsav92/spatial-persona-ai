import SwiftUI
import MetalKit
import QuartzCore
import simd

/// Windowed Metal Gaussian-splat viewer (same SplatRenderer as the immersive path). Drag to orbit.
struct MetalSplatView: UIViewRepresentable {
    let asset: HeadAsset
    let model: AppModel
    func makeUIView(context: Context) -> MetalHostView { MetalHostView(asset: asset, model: model) }
    func updateUIView(_ v: MetalHostView, context: Context) {}
}

final class MetalHostView: UIView {
    override class var layerClass: AnyClass { CAMetalLayer.self }
    private var metalLayer: CAMetalLayer { layer as! CAMetalLayer }
    private var renderer: SplatRenderer?
    private var set: GaussianSet?
    private var budget = AdaptiveBudget(tier: .high)
    private var link: CADisplayLink?
    private let model: AppModel
    private var yaw: Float = 0.25, pitch: Float = 0.0
    private let hud = UILabel()
    private var t0 = CACurrentMediaTime()
    private var lastQuality: DisplayQuality?
    private var errorText: String?

    init(asset: HeadAsset, model: AppModel) {
        self.model = model
        super.init(frame: .zero)
        guard let dev = MTLCreateSystemDefaultDevice(), let baked = asset.baked else { errorText = "No baked 4D Gaussians in this asset"; return }
        metalLayer.device = dev; metalLayer.pixelFormat = .bgra8Unorm; metalLayer.framebufferOnly = true
        do { renderer = try SplatRenderer(device: dev, colorFormat: .bgra8Unorm); set = try GaussianSet(spg4: baked.data, device: dev) }
        catch { errorText = "Metal setup failed: \(error)"; return }
        hud.numberOfLines = 0; hud.font = .monospacedSystemFont(ofSize: 13, weight: .regular); hud.textColor = .white
        hud.backgroundColor = UIColor.black.withAlphaComponent(0.4); hud.translatesAutoresizingMaskIntoConstraints = false
        addSubview(hud); NSLayoutConstraint.activate([hud.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8), hud.topAnchor.constraint(equalTo: topAnchor, constant: 8)])
        addGestureRecognizer(UIPanGestureRecognizer(target: self, action: #selector(pan(_:))))
    }
    required init?(coder: NSCoder) { fatalError() }

    @objc private func pan(_ g: UIPanGestureRecognizer) {
        let t = g.translation(in: self); g.setTranslation(.zero, in: self)
        yaw += Float(t.x) * 0.006; pitch = max(-0.6, min(0.6, pitch + Float(t.y) * 0.004))
    }
    override func didMoveToWindow() {
        super.didMoveToWindow()
        link?.invalidate(); link = nil
        if window != nil { link = CADisplayLink(target: self, selector: #selector(tick)); link?.add(to: .main, forMode: .common) }
    }
    override func layoutSubviews() {
        super.layoutSubviews()
        let s = max(1, traitCollection.displayScale)
        metalLayer.drawableSize = CGSize(width: max(16, bounds.width * s), height: max(16, bounds.height * s))
    }

    @objc private func tick() {
        if let e = errorText { hud.text = e; return }
        guard let r = renderer, let set = set else { return }
        if lastQuality != model.quality {
            lastQuality = model.quality
            budget.tier = QualityTier(rawValue: model.quality.rawValue) ?? .medium; budget.setCeiling(min(set.count, budget.tier.gaussianBudget))
        }
        guard let drawable = metalLayer.nextDrawable() else { return }
        let W = drawable.texture.width, H = drawable.texture.height
        let f = Float(0.5 * Double(H) / tan(30.0 * .pi / 360.0))
        let centre = SIMD3<Float>(0, 0.25, 0.07), radius: Float = 0.85 / model.avatarScale
        let eye = centre + radius * SIMD3(sin(yaw) * cos(pitch), sin(pitch), cos(yaw) * cos(pitch))
        let z = simd_normalize(centre - eye), x = simd_normalize(simd_cross(z, SIMD3(0, 1, 0))), y = simd_cross(z, x)
        var m = simd_float4x4(1)
        m.columns.0 = SIMD4(x.x, y.x, z.x, 0); m.columns.1 = SIMD4(x.y, y.y, z.y, 0); m.columns.2 = SIMD4(x.z, y.z, z.z, 0)
        m.columns.3 = SIMD4(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        let view = SplatView(worldToCamera: m, fx: f, fy: f, cx: Float(W) / 2, cy: Float(H) / 2, width: W, height: H)
        var frame = Int(model.frame)
        if model.playing { frame = Int((CACurrentMediaTime() - t0) * Double(set.fps) * model.speed) % max(1, set.frames) ; DispatchQueue.main.async { self.model.frame = Double(frame) } }
        let lod = AdaptiveBudget.lodFactor(distance: radius)
        let active = max(1000, Int(Float(budget.current) * lod))
        let cb = r.encode(set: set, frame: frame, views: [view], targets: [RenderTarget(texture: drawable.texture)], activeCount: active,
                          clear: MTLClearColorMake(0.01, 0.01, 0.015, 1)) { [weak self] ms in
            DispatchQueue.main.async {
                guard let self else { return }
                let b = self.budget.update(gpuMs: ms)
                self.hud.text = String(format: " Metal splats  %d / %d  GPU %.1f ms (ema %.1f, target %.1f)  budget %d  %dx%d  frame %d ", active, set.count, ms, self.budget.emaMs, self.budget.targetMs, b, W, H, frame)
            }
        }
        cb.present(drawable); cb.commit()
    }
}
