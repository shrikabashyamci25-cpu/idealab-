// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "trackweight-cli",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/Kyome22/OpenMultitouchSupport", from: "4.0.0")
    ],
    targets: [
        .executableTarget(
            name: "trackweight-cli",
            dependencies: [
                .product(name: "OpenMultitouchSupport", package: "OpenMultitouchSupport")
            ]
        )
    ]
)
