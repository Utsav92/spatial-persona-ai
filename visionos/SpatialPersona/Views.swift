import SwiftUI
import RealityKit
import Charts

struct ViewerView: View {
    @Environment(AppModel.self) private var model
    var scale: Float = 1.0
    var body: some View {
        if let a = model.selected, model.representation == .metal {
            MetalSplatView(asset: a, model: model).id(a.manifest.id)
        } else if let a = model.selected {
            AvatarRealityView(asset: a, scale: scale)
        } else { ContentUnavailableView("No reconstruction loaded", systemImage: "person.crop.circle.badge.questionmark") }
    }
}

final class ControllerHolder { var controller: AvatarController? }

/// Window / volume RealityView hosting one AvatarController inside a manipulable Assembly.
struct AvatarRealityView: View {
    @Environment(AppModel.self) private var model
    let asset: HeadAsset
    var scale: Float
    @State private var holder = ControllerHolder()
    @State private var built = false          // flips after build so `update` re-runs and fits the avatar
    @State private var assembly = Assembly()
    private var controller: AvatarController? { holder.controller }
    var body: some View {
        GeometryReader3D { geo in
            RealityView { content in
                let c = AvatarController(asset: asset); holder.controller = c; c.assembly = assembly
                await c.build()
                assembly.content.addChild(c.root)
                let dirs: [SIMD3<Float>] = [[-1, 0.15, 0.3], [-0.35, 0.15, 0.3], [0.35, 0.15, 0.3], [1, 0.15, 0.3]]
                for (i, (e, n)) in zip(c.partEntities, ["head mesh", "point cloud", "gaussians", "baked 4D"]).enumerated() { assembly.adopt(e, name: n, direction: dirs[i]) }
                assembly.allowExplode = false            // explosion is a product feature (AirPods + case), not an avatar one
                content.add(assembly.rig)
                _ = content.subscribe(to: ManipulationEvents.WillBegin.self) { assembly.began($0.entity) }
                _ = content.subscribe(to: ManipulationEvents.WillEnd.self) { assembly.ended($0.entity) }
                model.transformSource = assembly
                _ = content.subscribe(to: SceneEvents.Update.self) { ev in c.tick(dt: ev.deltaTime, state: model) }
                built = true
            } update: { content in
                // Fit the head+shoulders bust (~0.38 x 0.45 m in model space) to the panel's real extent in scene metres, centred on the face.
                _ = built
                let box = content.convert(geo.frame(in: .local), from: .local, to: .scene)
                let needW: Float = model.representation == .all ? 0.95 : 0.38     // 'all' lays four heads side by side
                let fit = 0.92 * min(box.extents.x / needW, box.extents.y / 0.45)
                let s = (fit.isFinite && fit > 0 ? fit : 1.0) * model.avatarScale
                controller?.root.scale = SIMD3(repeating: s)
                controller?.root.position = [0, -0.17 * s, -0.07 * s]
                if model.resetNonce != lastReset { lastReset = model.resetNonce; assembly.resetTransforms() }
            }
        }
    }
    @State private var lastReset = 0
}

/// AirPods Pro + case with the same manipulation hierarchy, auto-expansion, clipping and lighting.
struct ProductRealityView: View {
    @Environment(AppModel.self) private var model
    @State private var product = ProductController()
    @State private var lastReset = 0
    @State private var status = "Loading…"
    var body: some View {
        GeometryReader3D { geo in
            RealityView { content in
                await product.build()
                status = product.loadError ?? ""
                guard product.ready else { return }
                content.add(product.assembly.rig)
                let asm = product.assembly
                _ = content.subscribe(to: ManipulationEvents.WillBegin.self) { asm.began($0.entity) }
                _ = content.subscribe(to: ManipulationEvents.WillEnd.self) { asm.ended($0.entity) }
                model.transformSource = product.assembly
                _ = content.subscribe(to: SceneEvents.Update.self) { _ in product.tick(state: model) }
            } update: { content in
                let box = content.convert(geo.frame(in: .local), from: .local, to: .scene)
                let fit = 0.40 * min(box.extents.x / 0.27, box.extents.y / 0.22)
                if fit.isFinite, fit > 0 { product.assembly.content.scale = SIMD3(repeating: 4 * fit * model.avatarScale) }
                if model.resetNonce != lastReset { lastReset = model.resetNonce; product.assembly.resetTransforms() }
            }
            .overlay { if !status.isEmpty { Text(status).foregroundStyle(.secondary) } }
        }
    }
}

struct ProductSection: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        HStack(spacing: 0) {
            ProductRealityView().frame(minWidth: 420)
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Product Studio").font(.title2.weight(.semibold))
                    Text("AirPods Pro + charging case. Procedural Blender model (approximate public dimensions) — not Apple's CAD or assets.").font(.caption).foregroundStyle(.secondary)
                    Text("Parts: top enclosure · lid magnet · hinge · bottom enclosure · bottom insert · battery · logic board · 2 earbuds").font(.caption)
                    CommonControls()
                    Button("Reset transforms") { model.resetTransform() }
                }.padding(24)
            }.frame(width: 340).frame(minHeight: 0, idealHeight: 560, maxHeight: .infinity).background(.regularMaterial)
        }.navigationTitle("Product Studio")
    }
}

struct StudioView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.openImmersiveSpace) private var openImmersive
    @Environment(\.dismissImmersiveSpace) private var dismissImmersive
    @Environment(\.openWindow) private var openWindow
    @Environment(\.dismissWindow) private var dismissWindow
    var body: some View {
        @Bindable var m = model
        NavigationSplitView {
            List(Section.allCases, selection: Binding(get: { Optional(model.section) }, set: { if let s = $0 { model.section = s } })) { s in
                Label(s.rawValue, systemImage: s.icon).tag(s)
            }.navigationTitle("Spatial Persona AI")
        } detail: {
            Group {
                switch model.section {
                case .library: LibraryView()
                case .product: ProductSection()
                case .metal: ViewerSection(rep: .metal, title: "Metal Splat Studio") { MetalControls() }
                case .lab: LabView()
                case .pointcloud: ViewerSection(rep: .points, title: "Point Cloud Studio") { PointControls() }
                case .gaussians: ViewerSection(rep: .gaussians, title: "Gaussian Studio") { GaussianControls() }
                case .motion: ViewerSection(rep: .baked4D, title: "4D Motion Studio") { MotionControls() }
                case .expression: ViewerSection(rep: .mesh, title: "Expression Studio") { ExpressionControls() }
                case .talk: ViewerSection(rep: .mesh, title: "Talk Studio") { TalkControls() }
                case .dashboard: DashboardView()
                case .export: ExportView()
                }
            }
            .toolbar { ToolbarItemGroup(placement: .bottomOrnament) {
                Picker("Environment", selection: $m.environment) { ForEach(StudioEnvironment.allCases) { Text($0.rawValue).tag($0) } }.frame(width: 260)
                Button(model.immersiveOpen ? "Leave immersive" : "Open immersive") {
                    Task {
                        if model.immersiveOpen { await dismissImmersive(); model.immersiveOpen = false }
                        else if case .opened = await openImmersive(id: "studio") { model.immersiveOpen = true }
                    }
                }
                Button("Metal immersive") {
                    Task { if case .opened = await openImmersive(id: "splat") { model.immersiveOpen = true } }
                }
                Button("AirPods showcase") {
                    Task { if case .opened = await openImmersive(id: "showcase") { model.immersiveOpen = true; dismissWindow(id: "main") } }
                }
                Button("Reset transform") { model.resetTransform() }
            } }
        }
        .onAppear {
            if model.assets.isEmpty { model.load() }
            if let id = model.pendingImmersive { model.pendingImmersive = nil; Task { _ = await openImmersive(id: id); model.immersiveOpen = true; if UserDefaults.standard.bool(forKey: "hidewindow") { try? await Task.sleep(nanoseconds: 400_000_000); dismissWindow(id: "main") } } }
        }
    }
}

struct ViewerSection<C: View>: View {
    @Environment(AppModel.self) private var model
    let rep: Representation; let title: String
    @ViewBuilder var controls: () -> C
    var body: some View {
        @Bindable var m = model
        HStack(spacing: 0) {
            ViewerView(scale: 2.2).frame(minWidth: 420).onAppear { model.representation = model.launchRep ?? rep }
            VStack(alignment: .leading, spacing: 14) {
                Text(title).font(.title2.weight(.semibold))
                Picker("Representation", selection: $m.representation) { ForEach(Representation.allCases) { Text($0.rawValue).tag($0) } }
                if let a = model.selected {
                    Text("\(a.vertexCount) vertices · \(a.binding.count) Gaussians/points · \(a.manifest.frames) frames").font(.caption).foregroundStyle(.secondary)
                }
                ScrollView { VStack(alignment: .leading, spacing: 12) { controls(); if rep != .metal { CommonControls(explode: false) } } }.frame(minHeight: 0, idealHeight: 520, maxHeight: .infinity)
            }.padding(24).frame(width: 340).background(.regularMaterial)
        }.navigationTitle(title)
    }
}

struct PointControls: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading) {
            Picker("Density", selection: $m.quality) { ForEach(DisplayQuality.allCases) { Text("\($0.rawValue) (\($0.budget))").tag($0) } }
            Text("Point size \(m.pointSize * 1000, specifier: "%.1f") mm"); Slider(value: $m.pointSize, in: 0.0006...0.004)
            Text("Opacity \(Int(m.pointOpacity * 100))%"); Slider(value: $m.pointOpacity, in: 0.1...1)
            Text("Colour tint \(Int(m.pointTintAmount * 100))% (0% = observed colour)"); Slider(value: $m.pointTintAmount, in: 0...1)
            Text("Tint hue"); Slider(value: $m.pointHue, in: 0...1)
            Text("Confidence view is available in the Python viewer only (per-point confidence is not in the binding asset).").font(.caption).foregroundStyle(.secondary)
        }
    }
}
struct MetalControls: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading) {
            Picker("Quality tier", selection: $m.quality) { ForEach(DisplayQuality.allCases) { Text($0.rawValue).tag($0) } }
            Text("Tiers cap at 50k / 150k / 500k / 1M Gaussians; the live budget adapts to measured GPU time (see HUD). This asset has \(model.selected?.baked?.N ?? 0) Gaussians, so higher tiers are bounded by the asset.").font(.caption).foregroundStyle(.secondary)
            Text("Drag to orbit. Simulator GPU timings are not Vision Pro timings.").font(.caption).foregroundStyle(.secondary)
        }
    }
}
struct GaussianControls: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading) {
            Picker("Quality", selection: $m.quality) { ForEach(DisplayQuality.allCases) { Text($0.rawValue).tag($0) } }
            Text("Rendered as oriented discs on the RealityKit fallback (no true alpha splatting). True alpha splatting is in Metal Splat Studio.").font(.caption).foregroundStyle(.secondary)
        }
    }
}
struct MotionControls: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading) {
            HStack { Button(model.playing ? "Pause" : "Play", systemImage: model.playing ? "pause.fill" : "play.fill") { model.playing.toggle(); model.liveExpression = false }
                Button("", systemImage: "backward.frame") { model.playing = false; model.frame = max(0, model.frame - 1) }
                Button("", systemImage: "forward.frame") { model.playing = false; model.frame = min(Double((model.selected?.frameCount ?? 1) - 1), model.frame + 1) } }
            Slider(value: $m.frame, in: 0...Double(max(1, (model.selected?.frameCount ?? 2) - 1)))
            Text("Frame \(Int(model.frame)) / \(model.selected?.frameCount ?? 0)").font(.caption.monospacedDigit())
            Text("Speed \(m.speed, specifier: "%.2f")×"); Slider(value: $m.speed, in: 0.1...2)
            Text("Plays the observed motion fitted from the input video (not synthesised).").font(.caption).foregroundStyle(.secondary)
        }
    }
}
struct ExpressionControls: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        @Bindable var m = model
        VStack(alignment: .leading) {
            Text("Intensity \(m.intensity, specifier: "%.2f")"); Slider(value: $m.intensity, in: 0...1.5)
            if let a = model.selected, !a.blendNames.isEmpty {
                ForEach(Array(a.blendNames.enumerated()), id: \.offset) { i, n in
                    if i < model.weights.count {
                        HStack { Text(n.replacingOccurrences(of: "_", with: " ")).font(.caption).frame(width: 110, alignment: .leading)
                            Slider(value: Binding(get: { Double(model.weights[i]) }, set: { model.weights[i] = Float($0); model.liveExpression = true }), in: 0...1.5) }
                    }
                }
                HStack { Button("Neutral") { model.weights = Array(repeating: 0, count: a.blendNames.count); model.liveExpression = true }
                    Button("Smile") { model.drive(["happy": 1]) }; Button("Wink") { model.drive(["wink_left": 1]) }
                    Button("Recorded") { model.liveExpression = false } }
            } else { Text("This asset has no blendshape deltas.").foregroundStyle(.secondary) }
            Text("Sliders blend real GNM expression deltas exported from the model (linear; pose correctives not applied on device).").font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct LibraryView: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        ScrollView {
            if let e = model.loadError { Text(e).foregroundStyle(.red).padding() }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 300))], spacing: 20) {
                ForEach(model.assets, id: \.manifest.id) { a in
                    VStack(alignment: .leading, spacing: 8) {
                        if let img = UIImage(contentsOfFile: a.dir.appendingPathComponent("input_frame.jpg").path) {
                            Image(uiImage: img).resizable().scaledToFill().frame(height: 180).clipped().clipShape(RoundedRectangle(cornerRadius: 16))
                        }
                        Text(a.manifest.title).font(.headline)
                        Text("\(a.manifest.provenance.kind) · \(a.manifest.frames) frames @ \(Int(a.manifest.fps)) fps").font(.caption).foregroundStyle(.secondary)
                        Text(a.manifest.provenance.consent).font(.caption2).foregroundStyle(.secondary)
                        Button(model.selected === a ? "Selected" : "Open") { model.select(a); model.section = .motion }.buttonStyle(.borderedProminent)
                    }.padding().background(.regularMaterial, in: RoundedRectangle(cornerRadius: 24))
                }
            }.padding(28)
            if model.assets.isEmpty { ContentUnavailableView("No reconstructions found", systemImage: "tray", description: Text("Bundle assets under SampleAssets/ or import into Documents/assets.")) }
        }.navigationTitle("Spatial Studio")
    }
}

struct LabView: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        ScrollView {
            if let a = model.selected {
                let panels = [("Input frame", "input_frame.jpg"), ("Detected landmarks (GLR, 729)", "landmarks.jpg"), ("Fitted GNM mesh overlay", "mesh_overlay.jpg"), ("Depth (rendered from fitted mesh)", "depth.png")]
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 260))], spacing: 16) {
                    ForEach(panels, id: \.1) { p in
                        VStack { if let img = UIImage(contentsOfFile: a.dir.appendingPathComponent(p.1).path) { Image(uiImage: img).resizable().scaledToFit().clipShape(RoundedRectangle(cornerRadius: 12)) }
                            else { Text("missing").foregroundStyle(.secondary) }
                            Text(p.0).font(.caption) }
                    }
                }.padding(24)
                VStack(alignment: .leading, spacing: 6) {
                    Text("Provenance & what is observed vs inferred").font(.headline)
                    ForEach(a.manifest.notes, id: \.self) { Text("• \($0)").font(.callout) }
                    Text("Processing status: offline reconstruction completed in Python; this app only visualises exported assets.").font(.caption).foregroundStyle(.secondary)
                }.padding(.horizontal, 28)
            }
        }.navigationTitle("Reconstruction Lab")
    }
}

struct DashboardView: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        ScrollView {
            if let a = model.selected {
                VStack(alignment: .leading, spacing: 20) {
                    if let note = a.manifest.metricsNote { Text(note).font(.callout).foregroundStyle(.secondary) }
                    if let ab = a.manifest.ablation, !ab.isEmpty {
                        Text("4D ablation — held-out PSNR (dB)").font(.headline)
                        Chart(ab, id: \.name) { BarMark(x: .value("PSNR", $0.psnr), y: .value("Config", $0.name)) }.frame(height: 160)
                        ForEach(ab, id: \.name) { Text("\($0.name): PSNR \($0.psnr, specifier: "%.2f") · SSIM \($0.ssim, specifier: "%.3f") · temporal err \($0.temporalErr, specifier: "%.4f")").font(.caption.monospacedDigit()) }
                    }
                    if let c = a.manifest.trainingCurve, !c.isEmpty {
                        Text("Training PSNR").font(.headline)
                        Chart(c, id: \.iter) { LineMark(x: .value("iter", $0.iter), y: .value("PSNR", $0.psnr)) }.frame(height: 160)
                    }
                    if a.manifest.ablation == nil && a.manifest.trainingCurve == nil { Text("No measured metrics attached to this asset. Metrics are only shown when computed against real references.") }
                }.padding(28)
            }
        }.navigationTitle("Research Dashboard")
    }
}

struct ExportView: View {
    @Environment(AppModel.self) private var model
    var body: some View {
        List {
            if let a = model.selected {
                ForEach(["head.obj", "head.glb", "head.usdz", "pointcloud.ply", "pointcloud.pcd", "pointcloud.xyz", "gaussians_static.ply", "gaussians_4d.spg4", "params.npz", "animation.json"], id: \.self) { f in
                    let url = a.dir.appendingPathComponent(f)
                    if FileManager.default.fileExists(atPath: url.path) { ShareLink(item: url) { Label(f, systemImage: "doc") } }
                    else { Label("\(f) (not produced)", systemImage: "xmark.circle").foregroundStyle(.secondary) }
                }
            }
        }.navigationTitle("Export Studio")
    }
}
