import SwiftUI
import RealityKit
import AVFoundation
import Observation

// MARK: script (produced by scripts/make_showcase.py)
struct ShowcaseScript: Decodable {
    struct Person: Decodable { var asset: String; var name: String; var role: String; var voice: String; var pan: Float }
    struct Clip: Decodable { var on: Bool?; var axis: Int?; var from: Float?; var to: Float?; var dur: Double? }
    struct Action: Decodable { var hide: [String]?; var ghost: Bool?; var exp: Float?; var lid: Float?; var light: String?; var clip: Clip?; var yaw: Float? }
    struct Line: Decodable {
        var i: Int; var speaker: Int; var t0: Double; var t1: Double; var text: String; var chip: String
        var action: Action?; var audio: String; var weights: [String: [Float]]; var focus: [String]?
    }
    var product: String?; var title: String?
    var fps: Double; var total: Double; var start: Double; var people: [Person]; var lines: [Line]
}

@MainActor @Observable
final class ShowcaseState {
    var t: Double = -1
    var speaker = -1
    var text = ""
    var chip = ""
    var focus: [String] = []
    var done = false
    var title = "AirPods Pro · design review"
}

/// Drives four avatars, the exploding CAD, lighting and clipping from one clock.
@MainActor
final class ShowcaseDriver {
    let script: ShowcaseScript; let state: ShowcaseState; let model: AppModel
    var avatars: [AvatarController] = []; var homes: [SIMD3<Float>] = []
    var product: ProductController!
    var labels: [String: (part: Entity, label: Entity)] = [:]
    private var start: Date?; private var applied = -1
    private var yaws: [Float] = [0, 0, 0, 0]; private var smile: [Float] = [0, 0, 0, 0]
    private var players: [AVAudioPlayer] = []
    private var clip: (t0: Double, dur: Double, from: Float, to: Float)?
    private var lidTarget: Float = 0
    private let closedTilt: Float = Float(UserDefaults.standard.string(forKey: "closedtilt") ?? "") ?? 0.0     // debug: -closedtilt 0.0 / -0.5
    private var yawTarget: Float = 0, yawNow: Float = 0      // radians; 180 deg shows the back (camera plateau)
    private var ghosted: [(ModelEntity, [any RealityKit.Material])] = []
    /// Glass-like see-through case shells so the internals read through them (clipping / cutaway scenes).
    private func setGhost(_ on: Bool) {
        if !on { for (e, m) in ghosted { e.model?.materials = m }; ghosted = []; return }
        guard ghosted.isEmpty else { return }
        for p in product.assembly.parts where product.ghostParts.contains(p.name) {
            func walk(_ e: Entity) {
                if let me = e as? ModelEntity, var mc = me.model {
                    ghosted.append((me, mc.materials))
                    mc.materials = mc.materials.map { m -> any RealityKit.Material in
                        guard var pbr = m as? PhysicallyBasedMaterial else { return m }
                        pbr.blending = .transparent(opacity: .init(floatLiteral: 0.26)); return pbr
                    }
                    me.model = mc
                }
                for c in e.children { walk(c) }
            }
            walk(p)
        }
    }
    private var baseScale: [ObjectIdentifier: SIMD3<Float>] = [:]      // parts carry their real size in the USD transform scale
    let center: SIMD3<Float>

    init(script: ShowcaseScript, state: ShowcaseState, model: AppModel, center: SIMD3<Float>) { self.script = script; self.state = state; self.model = model; self.center = center }

    static func load() -> ShowcaseScript? {
        let name = UserDefaults.standard.string(forKey: "showcase") ?? "showcase-iphone"     // -showcase showcase  => the AirPods demo
        guard let dir = Bundle.main.url(forResource: "SampleAssets", withExtension: nil)?.appendingPathComponent(name),
              let d = try? Data(contentsOf: dir.appendingPathComponent("script.json")) else { return nil }
        return try? JSONDecoder().decode(ShowcaseScript.self, from: d)
    }

    func begin(playAudio: Bool) {
        start = Date().addingTimeInterval(-UserDefaults.standard.double(forKey: "showcaseskip"))      // debug: -showcaseskip <seconds>
        guard playAudio, let dir = Bundle.main.url(forResource: "SampleAssets", withExtension: nil)?.appendingPathComponent(UserDefaults.standard.string(forKey: "showcase") ?? "showcase-iphone") else { return }
        try? AVAudioSession.sharedInstance().setCategory(.playback); try? AVAudioSession.sharedInstance().setActive(true)
        for l in script.lines {
            guard let p = try? AVAudioPlayer(contentsOf: dir.appendingPathComponent(l.audio)) else { continue }
            p.pan = script.people[l.speaker].pan; p.prepareToPlay(); p.play(atTime: p.deviceCurrentTime + l.t0 + 0.05); players.append(p)
        }
    }

    func tick() {
        guard let start else { return }
        let t = Date().timeIntervalSince(start)
        if t - state.t > 0.25 || state.t < 0 { state.t = t }          // low-rate: every write re-renders the overlays
        var speakerNow = -1; var active: ShowcaseScript.Line?
        for l in script.lines where t >= l.t0 && t < l.t1 { speakerNow = l.speaker; active = l }
        // text / chip: keep the last line visible until the next one starts
        if let l = script.lines.last(where: { $0.t0 <= t }) {
            let sp = speakerNow >= 0 ? speakerNow : l.speaker
            if state.speaker != sp { state.speaker = sp }
            if state.text != l.text { state.text = l.text; state.chip = l.chip }
            let f = l.focus ?? []; if state.focus != f { state.focus = f }
        }
        if t > script.total - 1.5, !state.done { state.done = true }
        // timeline actions
        while applied + 1 < script.lines.count, t >= script.lines[applied + 1].t0 + 0.15 {
            applied += 1; if let a = script.lines[applied].action { apply(a, at: t) }
        }
        if let c = clip { let u = Float(max(0, min(1, (t - c.t0) / max(0.01, c.dur)))); model.clipPos = c.from + (c.to - c.from) * (u * u * (3 - 2 * u)) }
        model.lidOpen += (lidTarget - model.lidOpen) * 0.06
        // turntable on the CAD + emphasis pulse on the part being explained
        yawNow += (yawTarget - yawNow) * 0.035
        let eo = max(0, min(1, model.expansion)); let easeOpen = eo * eo * (3 - 2 * eo)
        let swing: Float = product.kind == .iphone ? 0.30 : 0.55
        let yaw = simd_quatf(angle: yawNow + (product.kind == .iphone ? -0.62 * easeOpen : 0) + Float(Double(swing) * sin(t * 0.32)), axis: [0, 1, 0])
        // closed iPhone stands upright facing the viewer (90 deg); as it opens it leans back so the stack reads (about 29 deg)
        let e = max(0, min(1, model.expansion)); let ease = e * e * (3 - 2 * e)
        let tilt = product.kind == .iphone ? simd_quatf(angle: .pi * (closedTilt + 0.06 * ease), axis: [1, 0, 0]) : simd_quatf(angle: 0, axis: [1, 0, 0])
        product.assembly.rig.orientation = yaw * tilt
        for p in product.assembly.parts {
            let on = state.focus.contains(p.name) && model.expansion > 0.3
            let k = ObjectIdentifier(p); if baseScale[k] == nil { baseScale[k] = p.scale }
            let base = baseScale[k]!
            let target: Float = on ? 1 + 0.07 * Float(sin(t * 7)) : 1
            p.scale += (base * target - p.scale) * 0.3
        }
        product.tick(state: model)
        for (name, pl) in labels {
            let i = state.focus.firstIndex(of: name) ?? 0
            let side: Float = (name == "bud_left" || i % 2 == 1) ? -1 : 1
            let c = pl.part.visualBounds(relativeTo: nil).center
            pl.label.position = [center.x + side * (product.kind == .iphone ? 0.23 : 0.27), c.y, center.z + 0.12]
        }
        // avatars: lips from the per-line viseme tracks, gaze toward whoever is talking, listeners smile
        for (j, a) in avatars.enumerated() {
            guard let asset = a.assetRef else { continue }
            var w = [Float](repeating: 0, count: asset.blendNames.count)
            if let l = active, l.speaker == j {
                let f = (t - l.t0) * script.fps; let i = Int(f); let u = Float(f - Double(i))
                for (k, name) in asset.blendNames.enumerated() { if let tr = l.weights[name], i + 1 < tr.count { w[k] = tr[i] * (1 - u) + tr[i + 1] * u } }
            }
            let s: Float = speakerNow == j ? 0.15 : (speakerNow >= 0 ? 0.34 : 0.12)
            smile[j] += (s - smile[j]) * 0.08
            if let hi = asset.blendNames.firstIndex(of: "happy") { w[hi] = max(w[hi], (smile[j] * 25).rounded() / 25) }
            a.weightsOverride = w
            // heads are fixed (no turning): the face texture comes from frontal video and degrades when turned
            a.root.orientation = simd_quatf(angle: atan2(-homes[j].x, -homes[j].z), axis: [0, 1, 0])   // fixed: face the viewer
            a.tick(dt: 1.0 / 60, state: model)
        }
    }

    private func apply(_ a: ShowcaseScript.Action, at t: Double) {
        if let e = a.exp { model.autoExpand = true; model.expansionTarget = e }
        if let l = a.lid { lidTarget = l }
        if let y = a.yaw { yawTarget = y * .pi / 180 }
        if let g = a.ghost { setGhost(g) }
        if let h = a.hide { for p in product.assembly.parts { p.isEnabled = !h.contains(p.name) } }
        if let n = a.light, let p = LightingPreset(rawValue: n) { model.lighting = p }
        if let c = a.clip {
            if let on = c.on { model.clipEnabled = on; if !on { clip = nil } }
            if let ax = c.axis { model.clipAxis = ax }
            if let f = c.from, let to = c.to { model.clipPos = f; clip = (t, c.dur ?? 3, f, to) }
        }
    }
}

// MARK: views
struct CaptionCard: View {
    let state: ShowcaseState; let script: ShowcaseScript
    var body: some View {
        let p = state.speaker >= 0 ? script.people[state.speaker] : nil
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                if let p { Text(p.name).font(.title2.weight(.semibold)); Text(p.role).font(.callout).foregroundStyle(.secondary) }
                Spacer()
                if !state.chip.isEmpty { Text(state.chip).font(.callout.weight(.medium)).padding(.horizontal, 14).padding(.vertical, 6).background(.blue.opacity(0.35), in: Capsule()) }
            }
            Text(state.text).font(.title3).fixedSize(horizontal: false, vertical: true)
        }
        .padding(26).frame(width: 760, alignment: .leading).glassBackgroundEffect()
    }
}

struct NameTag: View {
    let state: ShowcaseState; let p: ShowcaseScript.Person; let idx: Int
    var body: some View {
        let on = state.speaker == idx && state.t >= 0 && !state.done
        HStack(spacing: 10) {
            Image(systemName: on ? "waveform" : "person.fill").symbolEffect(.variableColor.iterative, isActive: on).foregroundStyle(on ? .green : .secondary)
            VStack(alignment: .leading, spacing: 1) { Text(p.name).font(.headline); Text(p.role).font(.caption).foregroundStyle(.secondary) }
        }
        .padding(.horizontal, 20).padding(.vertical, 12).glassBackgroundEffect()
        .overlay(RoundedRectangle(cornerRadius: 30).stroke(on ? Color.green : .clear, lineWidth: 3))
        .scaleEffect(on ? 1.08 : 1.0).animation(.easeOut(duration: 0.25), value: on)
    }
}

struct PartLabel: View {
    let text: String; let show: Bool
    var body: some View {
        Text(text).font(.callout.weight(.medium)).padding(.horizontal, 16).padding(.vertical, 8).glassBackgroundEffect()
            .opacity(show ? 1 : 0).animation(.easeInOut(duration: 0.3), value: show)
    }
}

struct ControlBar: View {
    let state: ShowcaseState; let script: ShowcaseScript
    var body: some View {
        HStack(spacing: 18) {
            Image(systemName: state.done ? "arrow.counterclockwise" : "play.fill")
            ProgressView(value: min(1, max(0, state.t / script.total))).frame(width: 340)
            Text(state.title).font(.callout.weight(.medium))
            Text(script.product == "iphone" ? "Unofficial demo · not affiliated with Apple · AI-generated personas" : "AI-generated personas").font(.caption).foregroundStyle(.secondary)
        }.padding(.horizontal, 26).padding(.vertical, 14).glassBackgroundEffect()
    }
}

struct ShowcaseView: View {
    @Environment(AppModel.self) private var model
    @State private var state = ShowcaseState()
    @State private var driver: ShowcaseDriver?
    private let script = ShowcaseDriver.load()
    var body: some View {
        if let script {
            RealityView { content, att in
                let center: SIMD3<Float> = [0, 1.50, -1.45]
                let d = ShowcaseDriver(script: script, state: state, model: model, center: center); driver = d
                if let t = script.title { state.title = t }
                let world = Entity(); content.add(world)
                // CAD
                let prod = ProductController(kind: script.product == "iphone" ? .iphone : .airpods); await prod.build(); d.product = prod
                let ps = prod.contentScale; prod.assembly.content.scale = [ps, ps, ps]; prod.assembly.content.position = [0, (prod.kind == .iphone ? -0.0044 : -0.0226) * ps, 0]
                prod.assembly.rig.position = center; world.addChild(prod.assembly.rig)
                model.autoExpand = true; model.expansionTarget = 0; model.expansion = 0; model.lidOpen = 0; model.clipEnabled = false; model.lighting = .sunset
                // avatars on an arc behind/around the CAD
                let xs: [Float] = [-1.08, -0.54, 0.54, 1.08], zs: [Float] = [-1.55, -1.78, -1.78, -1.55]
                for (j, pe) in script.people.enumerated() {
                    guard let asset = model.assets.first(where: { $0.manifest.id == pe.asset }) else { continue }
                    let c = AvatarController(asset: asset); c.fixedRep = .mesh; c.follower = true; c.withHair = false; c.assetRef = asset
                    await c.build()
                    let xi = 3 - j                       // positions interchanged: left-to-right is now Priya, Kenji, Marcus, Maya
                    let home: SIMD3<Float> = [xs[xi], 1.32, zs[xi]]; d.homes.append(home)
                    c.root.scale = [1.4, 1.4, 1.4]; c.root.position = home - [0, 0.17 * 1.4, 0]
                    c.root.components.set(ImageBasedLightReceiverComponent(imageBasedLight: prod.assembly.light.iblEntity))
                    world.addChild(c.root); d.avatars.append(c)
                    if let tag = att.entity(for: "name\(j)") { tag.position = [xs[xi], 1.02, zs[xi] + 0.2]; tag.scale = [1.7, 1.7, 1.7]; tag.components.set(BillboardComponent()); world.addChild(tag) }
                }
                if let e = att.entity(for: "caption") { e.position = [0, 1.10, -1.1]; e.components.set(BillboardComponent()); world.addChild(e) }
                if let e = att.entity(for: "bar") { e.position = [0, 1.92, -1.5]; e.components.set(BillboardComponent()); world.addChild(e) }
                if let e = att.entity(for: "flash") { e.position = [0, 1.5, -0.9]; world.addChild(e) }
                // labels float beside the part being explained (world space, in front of the CAD so nothing occludes them)
                for p in prod.assembly.parts {
                    if let l = att.entity(for: "label_\(p.name)") { l.components.set(BillboardComponent()); world.addChild(l); d.labels[p.name] = (p, l) }
                }
                let spk = model.selected // keep reference
                _ = spk
                _ = content.subscribe(to: SceneEvents.Update.self) { _ in d.tick() }
                d.begin(playAudio: UserDefaults.standard.object(forKey: "showcasemute") == nil)
            } update: { _, _ in
            } attachments: {
                Attachment(id: "caption") { CaptionCard(state: state, script: script) }
                Attachment(id: "bar") { ControlBar(state: state, script: script) }
                Attachment(id: "flash") { Rectangle().fill(.pink).frame(width: 900, height: 600).opacity(0) }
                ForEach(Array(script.people.enumerated()), id: \.offset) { j, p in Attachment(id: "name\(j)") { NameTag(state: state, p: p, idx: j) } }
                ForEach(Array(ProductController.partTitles.keys), id: \.self) { n in
                    Attachment(id: "label_\(n)") { PartLabel(text: ProductController.partTitles[n] ?? n, show: state.focus.contains(n)) }
                }
            }
        } else { Text("Showcase assets not bundled") }
    }
}
