// Unit tests for VJEPA2 Swift implementation
// These tests verify basic functionality of components

import XCTest
import MLX
import MLXNN
@testable import VJEPA2

final class VJEPA2Tests: XCTestCase {

    // MARK: - Positional Embedding Tests

    func testPositionalEmbedding1DShape() {
        let embedDim = 128
        let gridSize = 14

        let posEmbed = get1DSinCosPositionEmbed(embedDim: embedDim, gridSize: gridSize)

        XCTAssertEqual(posEmbed.ndim, 2, "Expected 2D output")
        XCTAssertEqual(posEmbed.shape[0], gridSize, "Expected first dimension to be gridSize")
        XCTAssertEqual(posEmbed.shape[1], embedDim, "Expected second dimension to be embedDim")
    }

    func testPositionalEmbedding2DShape() {
        let embedDim = 128
        let gridSize = 14

        let posEmbed = get2DSinCosPositionEmbed(embedDim: embedDim, gridSize: gridSize)

        XCTAssertEqual(posEmbed.ndim, 2, "Expected 2D output")
        XCTAssertEqual(posEmbed.shape[0], gridSize * gridSize, "Expected first dimension to be gridSize^2")
        XCTAssertEqual(posEmbed.shape[1], embedDim, "Expected second dimension to be embedDim")
    }

    func testPositionalEmbedding3DShape() {
        let embedDim = 128
        let gridSize = 14
        let gridDepth = 8

        let posEmbed = get3DSinCosPositionEmbed(
            embedDim: embedDim,
            gridSize: gridSize,
            gridDepth: gridDepth
        )

        XCTAssertEqual(posEmbed.ndim, 2, "Expected 2D output")
        XCTAssertEqual(
            posEmbed.shape[0],
            gridDepth * gridSize * gridSize,
            "Expected first dimension to be gridDepth * gridSize^2"
        )
        XCTAssertEqual(posEmbed.shape[1], embedDim, "Expected second dimension to be embedDim")
    }

    // MARK: - Patch Embedding Tests

    func testPatchEmbed2DShape() {
        let patchSize = 16
        let embedDim = 768
        let batchSize = 2
        let imageSize = 224

        let patchEmbed = PatchEmbed(patchSize: patchSize, inChannels: 3, embedDim: embedDim)
        let input = MLXRandom.normal([batchSize, imageSize, imageSize, 3])
        let output = patchEmbed(input)

        let expectedNumPatches = (imageSize / patchSize) * (imageSize / patchSize)

        XCTAssertEqual(output.ndim, 3, "Expected 3D output")
        XCTAssertEqual(output.shape[0], batchSize, "Expected batch size to be preserved")
        XCTAssertEqual(output.shape[1], expectedNumPatches, "Expected number of patches")
        XCTAssertEqual(output.shape[2], embedDim, "Expected embedding dimension")
    }

    func testPatchEmbed3DShape() {
        let patchSize = 16
        let tubeletSize = 2
        let embedDim = 768
        let batchSize = 2
        let numFrames = 16
        let imageSize = 224

        let patchEmbed = PatchEmbed3D(
            patchSize: patchSize,
            tubeletSize: tubeletSize,
            inChannels: 3,
            embedDim: embedDim
        )
        let input = MLXRandom.normal([batchSize, numFrames, imageSize, imageSize, 3])
        let output = patchEmbed(input)

        let expectedNumPatches = (numFrames / tubeletSize) * (imageSize / patchSize) * (imageSize / patchSize)

        XCTAssertEqual(output.ndim, 3, "Expected 3D output")
        XCTAssertEqual(output.shape[0], batchSize, "Expected batch size to be preserved")
        XCTAssertEqual(output.shape[1], expectedNumPatches, "Expected number of patches")
        XCTAssertEqual(output.shape[2], embedDim, "Expected embedding dimension")
    }

    // MARK: - MLP Tests

    func testMLPShape() {
        let inFeatures = 768
        let hiddenFeatures = 3072
        let batchSize = 4
        let seqLen = 196

        let mlp = MLP(inFeatures: inFeatures, hiddenFeatures: hiddenFeatures)
        let input = MLXRandom.normal([batchSize, seqLen, inFeatures])
        let output = mlp(input)

        XCTAssertEqual(output.shape, input.shape, "MLP should preserve input shape")
    }

    func testSwiGLUFFNShape() {
        let inFeatures = 768
        let hiddenFeatures = 3072
        let batchSize = 4
        let seqLen = 196

        let swiglu = SwiGLUFFN(inFeatures: inFeatures, hiddenFeatures: hiddenFeatures)
        let input = MLXRandom.normal([batchSize, seqLen, inFeatures])
        let output = swiglu(input)

        XCTAssertEqual(output.shape, input.shape, "SwiGLU should preserve input shape")
    }

    // MARK: - Attention Tests

    func testAttentionShape() {
        let dim = 768
        let numHeads = 12
        let batchSize = 2
        let seqLen = 196

        let attention = Attention(dim: dim, numHeads: numHeads)
        let input = MLXRandom.normal([batchSize, seqLen, dim])
        let output = attention(input)

        XCTAssertEqual(output.shape, input.shape, "Attention should preserve input shape")
    }

    func testRoPEAttentionShape() {
        let dim = 768
        let numHeads = 12
        let batchSize = 2
        let seqLen = 196
        let gridSize = 14

        let ropeAttention = RoPEAttention(dim: dim, numHeads: numHeads, gridSize: gridSize)
        let input = MLXRandom.normal([batchSize, seqLen, dim])
        let output = ropeAttention(input, T: 1, hPatches: gridSize, wPatches: gridSize)

        XCTAssertEqual(output.shape, input.shape, "RoPE Attention should preserve input shape")
    }

    func testCrossAttentionShape() {
        let dim = 768
        let numHeads = 12
        let batchSize = 2
        let numQueries = 1
        let numKeys = 196

        let crossAttn = CrossAttention(dim: dim, numHeads: numHeads)
        let q = MLXRandom.normal([batchSize, numQueries, dim])
        let x = MLXRandom.normal([batchSize, numKeys, dim])
        let output = crossAttn(q: q, x: x)

        XCTAssertEqual(output.shape[0], batchSize, "Expected batch size to be preserved")
        XCTAssertEqual(output.shape[1], numQueries, "Expected number of queries to be preserved")
        XCTAssertEqual(output.shape[2], dim, "Expected dimension to be preserved")
    }

    // MARK: - Block Tests

    func testBlockShape() {
        let dim = 768
        let numHeads = 12
        let batchSize = 2
        let seqLen = 196

        let block = Block(dim: dim, numHeads: numHeads)
        let input = MLXRandom.normal([batchSize, seqLen, dim])
        let output = block(input)

        XCTAssertEqual(output.shape, input.shape, "Block should preserve input shape")
    }

    // MARK: - Vision Transformer Tests

    func testVisionTransformerImageShape() {
        let batchSize = 1
        let imageSize = 224
        let patchSize = 16
        let embedDim = 768

        let vit = VisionTransformer(
            imgSize: (imageSize, imageSize),
            patchSize: patchSize,
            numFrames: 1,
            embedDim: embedDim,
            depth: 12,
            numHeads: 12
        )

        let input = MLXRandom.normal([batchSize, imageSize, imageSize, 3])
        let output = vit(input)

        let expectedNumPatches = (imageSize / patchSize) * (imageSize / patchSize)

        XCTAssertEqual(output.shape[0], batchSize, "Expected batch size to be preserved")
        XCTAssertEqual(output.shape[1], expectedNumPatches, "Expected number of patches")
        XCTAssertEqual(output.shape[2], embedDim, "Expected embedding dimension")
    }

    func testVisionTransformerVideoShape() {
        let batchSize = 1
        let numFrames = 16
        let imageSize = 224
        let patchSize = 16
        let tubeletSize = 2
        let embedDim = 768

        let vit = VisionTransformer(
            imgSize: (imageSize, imageSize),
            patchSize: patchSize,
            numFrames: numFrames,
            tubeletSize: tubeletSize,
            embedDim: embedDim,
            depth: 12,
            numHeads: 12
        )

        let input = MLXRandom.normal([batchSize, numFrames, imageSize, imageSize, 3])
        let output = vit(input)

        let expectedNumPatches = (numFrames / tubeletSize) * (imageSize / patchSize) * (imageSize / patchSize)

        XCTAssertEqual(output.shape[0], batchSize, "Expected batch size to be preserved")
        XCTAssertEqual(output.shape[1], expectedNumPatches, "Expected number of patches")
        XCTAssertEqual(output.shape[2], embedDim, "Expected embedding dimension")
    }

    // MARK: - Attentive Pooler Tests

    func testAttentivePoolerShape() {
        let numQueries = 1
        let embedDim = 768
        let numHeads = 12
        let batchSize = 4
        let seqLen = 1568

        let pooler = AttentivePooler(
            numQueries: numQueries,
            embedDim: embedDim,
            numHeads: numHeads
        )

        let input = MLXRandom.normal([batchSize, seqLen, embedDim])
        let output = pooler(input)

        XCTAssertEqual(output.shape[0], batchSize, "Expected batch size to be preserved")
        XCTAssertEqual(output.shape[1], numQueries, "Expected number of queries")
        XCTAssertEqual(output.shape[2], embedDim, "Expected embedding dimension")
    }

    func testAttentiveClassifierShape() {
        let embedDim = 768
        let numHeads = 12
        let numClasses = 174
        let batchSize = 4
        let seqLen = 1568

        let classifier = AttentiveClassifier(
            embedDim: embedDim,
            numHeads: numHeads,
            numClasses: numClasses
        )

        let input = MLXRandom.normal([batchSize, seqLen, embedDim])
        let output = classifier(input)

        XCTAssertEqual(output.shape[0], batchSize, "Expected batch size to be preserved")
        XCTAssertEqual(output.shape[1], numClasses, "Expected number of classes")
    }

    // MARK: - Integration Tests

    func testEndToEndImageClassification() {
        let batchSize = 1
        let imageSize = 224
        let patchSize = 16
        let embedDim = 768
        let numClasses = 174

        // Create encoder
        let encoder = VisionTransformer(
            imgSize: (imageSize, imageSize),
            patchSize: patchSize,
            numFrames: 1,
            embedDim: embedDim,
            depth: 12,
            numHeads: 12
        )

        // Create classifier
        let classifier = AttentiveClassifier(
            embedDim: embedDim,
            numHeads: 12,
            numClasses: numClasses
        )

        // Forward pass
        let input = MLXRandom.normal([batchSize, imageSize, imageSize, 3])
        let encoderOutput = encoder(input)
        let logits = classifier(encoderOutput)

        XCTAssertEqual(logits.shape[0], batchSize, "Expected batch size to be preserved")
        XCTAssertEqual(logits.shape[1], numClasses, "Expected number of classes")
    }

    func testEndToEndVideoClassification() {
        let batchSize = 1
        let numFrames = 16
        let imageSize = 224
        let patchSize = 16
        let tubeletSize = 2
        let embedDim = 768
        let numClasses = 174

        // Create encoder
        let encoder = VisionTransformer(
            imgSize: (imageSize, imageSize),
            patchSize: patchSize,
            numFrames: numFrames,
            tubeletSize: tubeletSize,
            embedDim: embedDim,
            depth: 12,
            numHeads: 12
        )

        // Create classifier
        let classifier = AttentiveClassifier(
            embedDim: embedDim,
            numHeads: 12,
            numClasses: numClasses
        )

        // Forward pass
        let input = MLXRandom.normal([batchSize, numFrames, imageSize, imageSize, 3])
        let encoderOutput = encoder(input)
        let logits = classifier(encoderOutput)

        XCTAssertEqual(logits.shape[0], batchSize, "Expected batch size to be preserved")
        XCTAssertEqual(logits.shape[1], numClasses, "Expected number of classes")
    }
}
