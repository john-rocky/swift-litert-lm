import Foundation

struct Project {
  let name: String
  var identifier: String { name.filter { $0.isLetter || $0.isNumber } }
  let folder: URL
  let package: URL?
  let bundle: Bool

  init(_ path: String, package: String? = nil, bundle: Bool = false) throws {
    folder = URL(fileURLWithPath: (path as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL
    name = folder.lastPathComponent
    guard name.range(of: "^[A-Za-z][A-Za-z0-9 _-]*$", options: .regularExpression) != nil else {
      throw Problem("Start the folder name with an English letter and use letters, digits, spaces, underscores or hyphens.")
    }
    self.bundle = bundle
    if let package {
      let url = URL(fileURLWithPath: (package as NSString).expandingTildeInPath, isDirectory: true).standardizedFileURL
      guard FileManager.default.fileExists(atPath: url.appendingPathComponent("Package.swift").path) else {
        throw Problem("Point --package at the folder containing Package.swift.")
      }
      self.package = url
    } else {
      self.package = nil
    }
    try checkDestination()
  }

  func checkDestination() throws {
    let fm = FileManager.default
    if fm.fileExists(atPath: folder.path) {
      guard (try? fm.contentsOfDirectory(atPath: folder.path).isEmpty) == true else {
        throw Problem("\(folder.path) is not empty. Choose a new folder.")
      }
    }
  }

  func write(source: Source, sample: Sample, model: URL?) throws {
    let fm = FileManager.default
    let xcode = "\(name).xcodeproj"
    let icon = "Assets.xcassets/AppIcon.appiconset"
    let resource = model.map { _ in "Weights." + source.url.pathExtension }
    let stage = folder.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString)")
    try fm.createDirectory(at: stage, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: stage) }
    func save(_ path: String, _ text: String) throws {
      try (text + "\n").write(to: stage.appendingPathComponent(path), atomically: true, encoding: .utf8)
    }
    try fm.createDirectory(at: stage.appendingPathComponent(xcode), withIntermediateDirectories: false)
    try fm.createDirectory(at: stage.appendingPathComponent(icon), withIntermediateDirectories: true)
    try Icon.png(letter: name.prefix(1).uppercased()).write(to: stage.appendingPathComponent(icon + "/Icon.png"))
    try save("Assets.xcassets/Contents.json", #"{"info":{"version":1,"author":"xcode"}}"#)
    try save(icon + "/Contents.json", """
    {
      "images": [{"filename":"Icon.png","idiom":"universal","platform":"ios","size":"1024x1024"}],
      "info": {"version":1,"author":"xcode"}
    }
    """)
    if let resource, let model { try fm.copyItem(at: model, to: stage.appendingPathComponent(resource)) }
    try save(xcode + "/project.pbxproj", projectFile(chat: source.asset.chat, camera: sample.camera, resource: resource))
    try save("\(name)App.swift", """
    import SwiftUI

    @main
    struct \(identifier)App: App {
      var body: some Scene {
        WindowGroup { ContentView() }
      }
    }
    """)
    try save("Model.swift", sample.code)
    try save("ContentView.swift", sample.view)
    try save("README.md", """
    # \(name)

    \(sample.summary)

    1. Open `\(xcode)` in Xcode.
    2. In Signing & Capabilities, choose your team and a bundle identifier of your own.
    3. Choose an iPhone with iOS 18 or later and press Run.

    \(resource == nil ? "The app downloads the model on its first start and keeps it." : "The model is inside the app.") `Model.swift` has the calculation, `ContentView.swift` the screen.

    Model: \(source.link.map { "[\($0.id)](\($0.page.absoluteString)), " } ?? "")`\(source.asset.name.oneLine)`. Licence: \(source.licence?.oneLine ?? "not stated, ask whoever made the model before you share the app").
    """)
    try checkDestination()
    if fm.fileExists(atPath: folder.path) {
      for file in try fm.contentsOfDirectory(atPath: stage.path) {
        try fm.moveItem(at: stage.appendingPathComponent(file), to: folder.appendingPathComponent(file))
      }
    } else {
      try fm.moveItem(at: stage, to: folder)
    }
  }

  func projectFile(chat: Bool, camera: Bool, resource: String?) -> String {
    let product = chat ? "LiteRTFoundation" : "LiteRTGraph"
    var objects = [String]()
    func add(_ fields: String) -> String {
      let id = String(format: "A%023d", objects.count + 1)
      objects.append("    \(id) = { \(fields) };")
      return id
    }
    func list(_ ids: [String]) -> String { "(" + ids.joined(separator: ", ") + ")" }
    var files = [String]()
    func file(_ path: String, _ type: String) -> String {
      let id = add("isa = PBXFileReference; lastKnownFileType = \(type); path = \(path.literal); sourceTree = \"<group>\";")
      files.append(id)
      return add("isa = PBXBuildFile; fileRef = \(id);")
    }
    let sources = ["\(name)App.swift", "Model.swift", "ContentView.swift"].map { file($0, "sourcecode.swift") }
    var resources = [file("Assets.xcassets", "folder.assetcatalog")]
    if let resource { resources.append(file(resource, "file")) }
    let app = add("isa = PBXFileReference; explicitFileType = wrapper.application; path = \"\(name).app\"; sourceTree = BUILT_PRODUCTS_DIR;")
    let products = add("isa = PBXGroup; children = (\(app)); name = Products; sourceTree = \"<group>\";")
    let group = add("isa = PBXGroup; children = \(list(files + [products])); sourceTree = \"<group>\";")
    let reference: String
    if let package {
      let common = zip(folder.pathComponents, package.pathComponents).prefix { $0 == $1 }.count
      let parents = Array(repeating: "..", count: folder.pathComponents.count - common)
      let relative = (parents + package.pathComponents.dropFirst(common)).joined(separator: "/")
      reference = add("isa = XCLocalSwiftPackageReference; relativePath = \(relative.literal);")
    } else {
      reference = add("""
      isa = XCRemoteSwiftPackageReference; repositoryURL = "https://github.com/john-rocky/swift-litert-lm";
      requirement = { kind = upToNextMajorVersion; minimumVersion = 0.8.0; };
      """)
    }
    let library = add("isa = XCSwiftPackageProductDependency; package = \(reference); productName = \(product);")
    let link = add("isa = PBXBuildFile; productRef = \(library);")
    func phase(_ type: String, _ ids: [String]) -> String {
      add("isa = PBX\(type)BuildPhase; buildActionMask = 2147483647; files = \(list(ids)); runOnlyForDeploymentPostprocessing = 0;")
    }
    let phases = [phase("Sources", sources), phase("Frameworks", [link]), phase("Resources", resources)]
    func configurations(_ settings: String) -> String {
      let ids = ["Debug", "Release"].map { mode in
        add("isa = XCBuildConfiguration; name = \(mode); buildSettings = { \(settings) };")
      }
      return add("isa = XCConfigurationList; buildConfigurations = \(list(ids)); defaultConfigurationIsVisible = 0; defaultConfigurationName = Release;")
    }
    let projectSettings = configurations("SDKROOT = iphoneos; IPHONEOS_DEPLOYMENT_TARGET = 18.0; SWIFT_VERSION = 6.0; CLANG_ENABLE_MODULES = YES;")
    let privacy = camera ? #"INFOPLIST_KEY_NSCameraUsageDescription = "Take a picture for on-device processing.";"# : ""
    let settings = configurations("""
      PRODUCT_NAME = "$(TARGET_NAME)"; PRODUCT_BUNDLE_IDENTIFIER = com.example.\(identifier.lowercased());
      CURRENT_PROJECT_VERSION = 1; MARKETING_VERSION = 1.0; TARGETED_DEVICE_FAMILY = 1;
      CODE_SIGN_STYLE = Automatic; ASSETCATALOG_COMPILER_APPICON_NAME = AppIcon;
      GENERATE_INFOPLIST_FILE = YES; INFOPLIST_KEY_UILaunchScreen_Generation = YES;
      INFOPLIST_KEY_UIApplicationSceneManifest_Generation = YES; \(privacy)
      LD_RUNPATH_SEARCH_PATHS = ("$(inherited)", "@executable_path/Frameworks");
    """)
    let target = add("""
      isa = PBXNativeTarget; name = "\(name)"; productName = "\(name)"; productReference = \(app);
      productType = "com.apple.product-type.application"; buildConfigurationList = \(settings);
      buildPhases = \(list(phases)); buildRules = (); dependencies = (); packageProductDependencies = (\(library));
    """)
    let root = add("""
      isa = PBXProject; buildConfigurationList = \(projectSettings); compatibilityVersion = "Xcode 14.0";
      developmentRegion = en; knownRegions = (en, Base); mainGroup = \(group); productRefGroup = \(products);
      packageReferences = (\(reference)); projectDirPath = ""; projectRoot = ""; targets = (\(target));
    """)
    return """
    // !$*UTF8*$!
    {
      archiveVersion = 1;
      classes = {};
      objectVersion = 56;
      objects = {
    \(objects.joined(separator: "\n"))
      };
      rootObject = \(root);
    }
    """
  }
}

struct Sample {
  let summary: String
  let code: String
  let view: String
  var camera = false
}
