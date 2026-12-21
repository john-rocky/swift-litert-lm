import SwiftUI

@main
@MainActor
struct PhotoAskApp: App {
    @StateObject private var model = PhotoAskModel()
    @State private var started = false

    var body: some Scene {
        WindowGroup {
            ContentView(model: model)
                .task {
                    guard !started else { return }
                    started = true
                    if let testCase = SelfTest.launchCase() {
                        await SelfTest(model: model, testCase: testCase).run()
                    } else {
                        await model.loadModel()
                    }
                }
        }
    }
}
