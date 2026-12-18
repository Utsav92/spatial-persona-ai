import SwiftUI
import Observation

enum Representation: String, CaseIterable, Identifiable {
    case metal = "Metal splats", mesh = "Anatomical mesh", points = "RGB point cloud", gaussians = "Gaussians (bound)", baked4D = "4D Gaussians (baked)", all = "Compare all"
    var id: String { rawValue }
}
enum DisplayQuality: String, CaseIterable, Identifiable {
    case low = "Low", medium = "Medium", high = "High", ultra = "Ultra"
    var id: String { rawValue }
    /// Runtime budget on the RealityKit fallback path (the Metal renderer targets 50k/150k/500k/1M; see README).
    var budget: Int { switch self { case .low: 5_000; case .medium: 15_000; case .high: 40_000; case .ultra: 100_000 } }
}
enum StudioEnvironment: String, CaseIterable, Identifiable {
    case mixed = "Mixed-reality persona", blackStudio = "Cinematic black studio", lab = "Research laboratory", telepresence = "Spatial telepresence"
    var id: String { rawValue }
}
enum Section: String, CaseIterable, Identifiable {
    case library = "Spatial Studio", product = "Product Studio", metal = "Metal Splat Studio", lab = "Reconstruction Lab", pointcloud = "Point Cloud Studio", gaussians = "Gaussian Studio",
         motion = "4D Motion Studio", expression = "Expression Studio", talk = "Talk Studio", dashboard = "Research Dashboard", export = "Export Studio"
    var id: String { rawValue }
    var icon: String {
        switch self { case .library: "square.grid.2x2"; case .metal: "sparkles"; case .product: "airpodspro"; case .talk: "waveform.and.mic"; case .lab: "flask"; case .pointcloud: "circle.grid.3x3"; case .gaussians: "circle.hexagongrid"
        case .motion: "play.rectangle"; case .expression: "face.smiling"; case .dashboard: "chart.xyaxis.line"; case .export: "square.and.arrow.up" }
    }
}

@MainActor @Observable
final class AppModel {
    var assets: [HeadAsset] = []
    var loadError: String?
    var selected: HeadAsset?
    var section: Section = .library
    var representation: Representation = .mesh
    var quality: DisplayQuality = .medium
    var environment: StudioEnvironment = .blackStudio
    var playing = true
    var speed: Double = 1.0
    var frame: Double = 0
    var liveExpression = false                 // false: recorded video motion, true: blendshape sliders
    var weights: [Float] = []
    var intensity: Float = 1.0
    var avatarScale: Float = 1.0
    var immersiveOpen = false
    var pointSize: Float = 0.0016
    var pointOpacity: Float = 1.0
    var pointHue: Float = 0.58
    var pointTintAmount: Float = 0.0
    var pendingImmersive: String?
    // lighting
    var lighting: LightingPreset = .studio
    var lightIntensity: Float = 1.0
    var lightYaw: Float = 0.7
    // manipulation hierarchy / auto-expansion / clipping
    var assemblyOpen = false              // false: whole assembly moves as one; true: each part is independently manipulable
    var autoExpand = true                 // expansion follows how much the user has scaled the assembly up
    var expansion: Float = 0              // 0 = assembled, 1 = fully exploded (live value; written by the assembly while animating)
    var expansionTarget: Float = 0        // Open / Close button: the assembly animates itself toward this
    var lidOpen: Float = 0                // 0 closed ... 1 open (hinge)
    var clipEnabled = false
    var clipAxis = 0                      // 0 x, 1 y, 2 z
    var clipPos: Float = 0.5              // 0...1 across the assembly extent
    var clipFlip = false
    var resetNonce = 0
    var launchRep: Representation?        // debug hook: -rep wins over a section's default representation
    var collab = Collaboration()
    weak var transformSource: TransformSource?

    func load() {
        var out: [HeadAsset] = []; var errs: [String] = []
        for u in AssetLibrary.discover() {
            do { out.append(try HeadAsset(dir: u)) } catch { errs.append("\(u.lastPathComponent): \(error)") }
        }
        assets = out; loadError = errs.isEmpty ? nil : errs.joined(separator: "\n")
        if selected == nil { select(out.first) }
        let ud = UserDefaults.standard   // debug/test hooks: -section "4D Motion Studio" -rep "Gaussians (bound)"
        if let v = ud.string(forKey: "asset"), let a = out.first(where: { $0.manifest.id == v }) { select(a) }
        if let v = ud.string(forKey: "section"), let sec = Section(rawValue: v) { section = sec }
        if ud.object(forKey: "popacity") != nil { pointOpacity = Float(ud.double(forKey: "popacity")) }
        if ud.object(forKey: "ptint") != nil { pointTintAmount = Float(ud.double(forKey: "ptint")) }
        if ud.object(forKey: "phue") != nil { pointHue = Float(ud.double(forKey: "phue")) }
        if let v = ud.string(forKey: "env"), let e = StudioEnvironment(rawValue: v) { environment = e }
        if let v = ud.string(forKey: "autoimmersive") { pendingImmersive = v }
        if let v = ud.string(forKey: "rep"), let r = Representation(rawValue: v) { representation = r; launchRep = r }
        if let v = ud.string(forKey: "lighting"), let l = LightingPreset(rawValue: v) { lighting = l }
        if ud.object(forKey: "lightint") != nil { lightIntensity = Float(ud.double(forKey: "lightint")) }
        if ud.object(forKey: "expansion") != nil { autoExpand = false; expansion = Float(ud.double(forKey: "expansion")) }
        if ud.object(forKey: "lid") != nil { lidOpen = Float(ud.double(forKey: "lid")) }
        if ud.object(forKey: "assemblyopen") != nil { assemblyOpen = ud.bool(forKey: "assemblyopen") }
        if let v = ud.string(forKey: "clip") { let p = v.split(separator: ","); clipEnabled = true; clipAxis = Int(p.first ?? "0") ?? 0; clipPos = Float(p.count > 1 ? String(p[1]) : "0.5") ?? 0.5; clipFlip = p.count > 2 }
    }
    func select(_ a: HeadAsset?) { selected = a; weights = Array(repeating: 0, count: a?.blendNames.count ?? 0); frame = 0 }
    func resetTransform() { avatarScale = 1.0; resetNonce += 1; expansion = 0; expansionTarget = 0; lidOpen = 0; assemblyOpen = false }

    /// Expression presets map onto GNM semantic-sampler labels (blendshape deltas exported by the Python side).
    func preset(_ name: String) {
        guard let a = selected else { return }
        weights = a.blendNames.map { $0 == name ? intensity : 0 }; liveExpression = true
    }
    func drive(_ labels: [String: Float]) {
        guard let a = selected else { return }
        weights = a.blendNames.map { (labels[$0] ?? 0) * intensity }; liveExpression = true
    }
}


@MainActor protocol TransformSource: AnyObject {
    func exportTransforms() -> [String: [Float]]
    func applyTransforms(_ t: [String: [Float]])
}

extension AppModel: SyncTarget {
    func snapshot() -> SyncState {
        var s = SyncState()
        s.assetID = selected?.manifest.id ?? ""; s.representation = representation.rawValue; s.playing = playing; s.speed = speed
        s.frame = playing ? 0 : frame; s.live = liveExpression; s.weights = weights
        s.lighting = lighting.rawValue; s.lightIntensity = lightIntensity; s.lightYaw = lightYaw; s.avatarScale = avatarScale
        s.assemblyOpen = assemblyOpen; s.autoExpand = autoExpand; s.expansion = autoExpand ? expansionTarget : expansion; s.lidOpen = lidOpen
        s.clipEnabled = clipEnabled; s.clipAxis = clipAxis; s.clipPos = clipPos; s.clipFlip = clipFlip
        s.scene = section == .product ? "product" : "avatar"
        s.transforms = transformSource?.exportTransforms() ?? [:]
        return s
    }
    func apply(_ s: SyncState) {
        if let a = assets.first(where: { $0.manifest.id == s.assetID }), a.manifest.id != selected?.manifest.id { select(a) }
        if let r = Representation(rawValue: s.representation) { representation = r }
        playing = s.playing; speed = s.speed; if !s.playing { frame = s.frame }
        liveExpression = s.live; if s.weights.count == weights.count { weights = s.weights }
        if let l = LightingPreset(rawValue: s.lighting) { lighting = l }
        lightIntensity = s.lightIntensity; lightYaw = s.lightYaw; avatarScale = s.avatarScale
        assemblyOpen = s.assemblyOpen; autoExpand = s.autoExpand; if s.autoExpand { expansionTarget = s.expansion } else { expansion = s.expansion }; lidOpen = s.lidOpen
        clipEnabled = s.clipEnabled; clipAxis = s.clipAxis; clipPos = s.clipPos; clipFlip = s.clipFlip
        if s.scene == "product", section != .product { section = .product } else if s.scene == "avatar", section == .product { section = .expression }
        transformSource?.applyTransforms(s.transforms)
    }
}
