// swift-tools-version: 5.9
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "VJEPA2",
    platforms: [
        .macOS(.v14),
        .iOS(.v16)
    ],
    products: [
        .library(
            name: "VJEPA2",
            targets: ["VJEPA2"]
        ),
        .executable(
            name: "VJEPA2macOSApp",
            targets: ["VJEPA2macOSApp"]
        ),
        .executable(
            name: "VJEPA2iOSApp",
            targets: ["VJEPA2iOSApp"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.18.0"),
    ],
    targets: [
        // Core model library
        .target(
            name: "VJEPA2",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            path: "VJEPA2/Sources",
            resources: [
                .process("Resources")
            ]
        ),

        // macOS App
        .executableTarget(
            name: "VJEPA2macOSApp",
            dependencies: ["VJEPA2"],
            path: "VJEPA2macOSApp"
        ),

        // iOS App
        .executableTarget(
            name: "VJEPA2iOSApp",
            dependencies: ["VJEPA2"],
            path: "VJEPA2iOSApp"
        ),

        // Tests
        .testTarget(
            name: "VJEPA2Tests",
            dependencies: ["VJEPA2"],
            path: "VJEPA2/Tests"
        ),

        // Cross-language comparison tests
        .testTarget(
            name: "CrossLanguageTests",
            dependencies: ["VJEPA2"],
            path: "CrossLanguageTests",
            resources: [
                .process("TestData")
            ]
        ),
    ]
)
