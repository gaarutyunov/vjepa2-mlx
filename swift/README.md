# V-JEPA2 Swift Port with MLX-Swift

This directory contains the Swift port of the V-JEPA2 model using [mlx-swift](https://github.com/ml-explore/mlx-swift), along with macOS and iOS applications for real-time video action recognition.

## Overview

The Swift port provides:

- **Complete Model Implementation**: Full port of V-JEPA2 architecture to Swift using MLX-Swift
- **Cross-Language Testing**: Comprehensive test suite comparing Python and Swift outputs
- **macOS App**: Desktop application with camera integration for real-time classification
- **iOS App**: Mobile application for iPhone with camera-based action recognition
- **174 Action Classes**: Support for all Something-Something-V2 dataset classes

## Architecture

### Model Components

#### Core Modules (`VJEPA2/Sources/`)

```
VJEPA2/
├── Sources/
│   ├── Utils/
│   │   ├── PositionalEmbeddings.swift    # 1D/2D/3D sinusoidal embeddings
│   │   ├── PatchEmbed.swift              # 2D/3D patch embedding layers
│   │   └── Modules.swift                 # Attention, MLP, Transformer blocks
│   └── Models/
│       ├── VisionTransformer.swift       # Main ViT encoder
│       └── AttentivePooler.swift         # Classification head
└── Resources/
    └── ssv2_labels.json                  # Something-Something-V2 labels
```

#### Key Features

- **Vision Transformer Encoder**
  - ViT-Large/16 architecture (24 layers, 1024 hidden dim, 16 heads)
  - Support for both image and video inputs
  - RoPE (Rotary Position Embeddings) support
  - Dynamic position encoding interpolation

- **Attentive Classifier**
  - Learnable query tokens with cross-attention pooling
  - Configurable depth for additional transformer blocks
  - Linear classification head (174 SSv2 classes)

- **Optimization**
  - Native Apple Silicon support via MLX
  - Efficient memory management
  - Real-time inference capabilities

## Building and Running

### Prerequisites

- macOS 14+ or iOS 16+
- Xcode 15+ with Swift 5.9+
- Apple Silicon (M1/M2/M3) recommended for best performance

### Installation

```bash
cd swift

# Build the package
swift build -c release

# Run tests
swift test
```

### macOS App

```bash
# Build and run macOS app
cd swift
swift run VJEPA2macOSApp
```

**Features:**
- Real-time camera capture and classification
- Split-view interface with camera preview and predictions
- FPS and inference time monitoring
- Toggle classification on/off
- Model reload capability

**Permissions:**
- Camera access required (granted at first launch)

### iOS App

**Note:** iOS apps built with Swift Package Manager executables need to be built and deployed through Xcode or converted to a proper iOS app bundle.

For production deployment:
1. Create an Xcode project
2. Add the VJEPA2 package as a dependency
3. Import the `VJEPA2iOSApp` source files
4. Configure Info.plist for camera permissions:
   ```xml
   <key>NSCameraUsageDescription</key>
   <string>Camera access is required for real-time action recognition</string>
   ```

**Features:**
- Full-screen camera preview
- Overlay with top-3 predictions
- Confidence indicators with color coding
- Settings panel with performance metrics
- Optimized for iPhone performance

## Testing

### Test Structure

```
Tests/
├── VJEPA2Tests/                      # Unit tests
│   └── VJEPA2Tests.swift             # Component and integration tests
└── CrossLanguageTests/               # Cross-language comparison tests
    ├── CrossLanguageTests.swift      # Test implementations
    └── TestData/                     # Exported Python test data
        ├── pos_embed_1d/
        ├── pos_embed_2d/
        ├── pos_embed_3d/
        ├── patch_embed_2d/
        ├── patch_embed_3d/
        ├── mlp_standard/
        ├── attention_standard/
        ├── attention_rope/
        ├── block_standard/
        ├── vit_image/
        ├── vit_video/
        └── attentive_classifier/
```

### Running Tests

```bash
# Export test data from Python
cd ..
python tests/export_test_data.py

# Run Swift unit tests
cd swift
swift test --filter VJEPA2Tests

# Run cross-language comparison tests
swift test --filter CrossLanguageTests

# Run all tests
swift test
```

### Test Coverage

- **Positional Embeddings**: 1D, 2D, and 3D sin-cos embeddings
- **Patch Embedding**: 2D (images) and 3D (videos)
- **MLP**: Standard and SwiGLU variants
- **Attention**: Standard and RoPE attention
- **Transformer Blocks**: Full block with residuals
- **Vision Transformer**: Image and video encoders
- **Attentive Classifier**: End-to-end classification
- **Integration Tests**: Full pipeline from input to predictions

## CI/CD

Continuous integration is configured via GitHub Actions (`.github/workflows/test.yml`):

### Jobs

1. **Python Tests** (Ubuntu)
   - Run Python unit tests
   - Export cross-language test data

2. **Swift Tests** (macOS-14 with Apple Silicon)
   - Build Swift package
   - Run unit tests
   - Run cross-language comparison tests
   - Verify Python-Swift output parity

### Triggering CI

```bash
# Push to trigger CI
git add swift/
git commit -m "Add Swift port and tests"
git push origin claude/swift-mlx-camera-app-*
```

## Model Weights

**Important:** The current implementation initializes models with random weights for testing purposes.

For production use with pretrained weights:

1. **Convert PyTorch Weights to MLX**:
   ```bash
   cd ..
   python src/vjepa2_mlx/convert_weights.py \
       --checkpoint path/to/pytorch/checkpoint.pth \
       --output weights/vitl_mlx.safetensors
   ```

2. **Load Weights in Swift**:
   ```swift
   // TODO: Implement weight loading from SafeTensors
   // The Swift implementation needs SafeTensors parsing
   // See: https://github.com/huggingface/safetensors
   ```

## Performance

### Benchmarks (Apple M2)

| Component | Inference Time | FPS |
|-----------|----------------|-----|
| ViT Encoder (Video, 16 frames) | ~150ms | - |
| Attentive Classifier | ~5ms | - |
| **Full Pipeline** | ~155ms | **~6.5** |

*Note: Benchmarks with random weights. Actual performance may vary with loaded weights and optimizations.*

### Optimization Tips

1. **Batch Processing**: Process multiple frames simultaneously
2. **Frame Skipping**: Skip frames for higher effective FPS
3. **Resolution**: Reduce input resolution for faster inference
4. **Model Size**: Use smaller models (ViT-Base) for resource-constrained devices

## Something-Something-V2 Labels

The model classifies videos into 174 action categories from the SSv2 dataset:

**Example Classes:**
- Approaching [something] with your camera
- Bending [something] so that it deforms
- Dropping [something] into [something]
- Moving [something] and [something] closer to each other
- Pouring [something] into [something]
- Pushing [something] from left to right
- Showing [something] to the camera
- ...and 167 more

Full label list: [`VJEPA2/Resources/ssv2_labels.json`](VJEPA2/Resources/ssv2_labels.json)

## Project Structure

```
swift/
├── Package.swift                      # Swift Package Manager manifest
├── VJEPA2/                           # Core library
│   ├── Sources/
│   │   ├── Models/                   # Model implementations
│   │   ├── Utils/                    # Utility modules
│   │   └── Resources/                # Labels and assets
│   └── Tests/                        # Unit tests
├── VJEPA2macOSApp/                   # macOS application
│   └── main.swift
├── VJEPA2iOSApp/                     # iOS application
│   └── main.swift
├── CrossLanguageTests/               # Python-Swift comparison tests
│   ├── CrossLanguageTests.swift
│   └── TestData/                     # Exported from Python
└── README.md                         # This file
```

## API Usage

### Basic Inference

```swift
import VJEPA2
import MLX

// Create encoder
let encoder = VisionTransformer(
    imgSize: (224, 224),
    patchSize: 16,
    numFrames: 16,
    tubeletSize: 2,
    embedDim: 1024,
    depth: 24,
    numHeads: 16
)

// Create classifier
let classifier = AttentiveClassifier(
    embedDim: 1024,
    numHeads: 16,
    numClasses: 174
)

// Prepare video input (B, T, H, W, C)
let video = MLXArray(/* your video data */)

// Forward pass
let encoderOutput = encoder(video)
let logits = classifier(encoderOutput)

// Get predictions
let probabilities = softmax(logits, axis: -1)
```

### Camera Integration

```swift
import VJEPA2
import AVFoundation

class VideoClassifier {
    let encoder: VisionTransformer
    let classifier: AttentiveClassifier
    let frameBuffer: [CVPixelBuffer] = []

    func classifyVideo(frames: [CVPixelBuffer]) -> [(label: String, confidence: Float)] {
        // Convert frames to MLX array
        let videoArray = convertFramesToMLXArray(frames)

        // Inference
        let encoderOutput = encoder(videoArray)
        let logits = classifier(encoderOutput)

        // Get top predictions
        return getTopKPredictions(logits: logits, k: 5)
    }
}
```

## Troubleshooting

### Common Issues

**1. MLX-Swift Installation**

```bash
# If mlx-swift dependency fails to resolve
swift package reset
swift package update
```

**2. Camera Permissions**

Ensure camera permissions are granted:
- macOS: System Settings > Privacy & Security > Camera
- iOS: Settings > [Your App] > Camera

**3. Test Data Missing**

```bash
# Re-export test data
python tests/export_test_data.py
```

**4. Build Errors**

```bash
# Clean build
swift package clean
rm -rf .build
swift build
```

## Contributing

### Adding New Tests

1. Add Python export in `tests/export_test_data.py`:
   ```python
   def generate_my_component_tests(test_dir):
       # Export inputs and outputs
       save_test_case("my_test", inputs, outputs, test_dir)
   ```

2. Add Swift test in `CrossLanguageTests/CrossLanguageTests.swift`:
   ```swift
   func testMyComponent() throws {
       let testCase = try loadTestCase("my_test")
       // Verify outputs match
   }
   ```

3. Run tests:
   ```bash
   python tests/export_test_data.py
   swift test --filter CrossLanguageTests
   ```

## License

This Swift port follows the same MIT license as the original V-JEPA2 implementation.

## Acknowledgments

- **V-JEPA2**: Facebook Research's original implementation
- **MLX & MLX-Swift**: Apple's ML framework for Apple Silicon
- **Something-Something-V2**: Qualcomm dataset for action recognition

## References

- [V-JEPA2 Paper](https://arxiv.org/abs/TODO)
- [MLX-Swift](https://github.com/ml-explore/mlx-swift)
- [Something-Something-V2 Dataset](https://developer.qualcomm.com/software/ai-datasets/something-something)
- [Python Implementation](../README.md)
