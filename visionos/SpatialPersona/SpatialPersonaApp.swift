import SwiftUI
import CompositorServices
import CompositorServices

@main
struct SpatialPersonaApp: App {
    @State private var model = AppModel()
    var body: some Scene {
        WindowGroup(id: "main") { StudioView().environment(model).task { await model.collab.observeSessions(model: model) } }
            .defaultSize(width: 1100, height: 720)
        WindowGroup(id: "volume") { ViewerView(scale: 2.0).environment(model) }
            .windowStyle(.volumetric).defaultSize(width: 0.6, height: 0.6, depth: 0.6, in: .meters)
        ImmersiveSpace(id: "studio") { ImmersiveView().environment(model) }
            .immersionStyle(selection: Binding<any ImmersionStyle>(get: {
                switch model.environment { case .mixed: return MixedImmersionStyle.mixed; case .telepresence: return ProgressiveImmersionStyle.progressive; default: return FullImmersionStyle.full }
            }, set: { _ in }), in: .mixed, .progressive, .full)
        ImmersiveSpace(id: "showcase") { ShowcaseView().environment(model) }
            .immersionStyle(selection: .constant(.mixed), in: .mixed)
        ImmersiveSpace(id: "splat") {
            CompositorLayer(configuration: SplatLayerConfiguration()) { layerRenderer in
                let loop = SplatRenderLoop(layerRenderer: layerRenderer, model: model)
                Task(priority: .high) { await loop.run() }
            }
        }.immersionStyle(selection: .constant(.full), in: .full)
    }
}
