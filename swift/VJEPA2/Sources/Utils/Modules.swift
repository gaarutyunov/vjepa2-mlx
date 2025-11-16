// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of this source tree.
//
// Swift port for mlx-swift

import Foundation
import MLX
import MLXNN
import MLXRandom

/// Apply RoPE rotation to queries or keys
/// - Parameters:
///   - x: input tensor of shape (B, numHeads, N, D)
///   - pos: position indices of shape (..., N)
/// - Returns: rotated tensor of same shape as x
func rotateQueriesOrKeys(_ x: MLXArray, pos: MLXArray) -> MLXArray {
    let B = x.shape[0]
    let numHeads = x.shape[1]
    let N = x.shape[2]
    let D = x.shape[3]

    assert(D % 2 == 0, "Embedding dimension must be a multiple of 2 for block matrix rotation")

    // Compute angle for each position
    var omega = MLXArray(0..<(D / 2)).asType(x.dtype)
    omega = omega / Float(D / 2)
    omega = 1.0 / pow(10000.0, omega)

    // Expand pos to match batch and num_heads
    var posExpanded = pos
    if pos.ndim == 1 {
        posExpanded = posExpanded.reshaped([1, 1, -1, 1])
    } else if pos.ndim == 3 {
        posExpanded = posExpanded.expandedDimensions(axis: 3)
    }

    let freq = posExpanded * omega

    // Build rotation matrix and apply
    let embSin = sin(freq)
    let embCos = cos(freq)

    // Replicate bug from original PyTorch implementation (needed for pretrained weights)
    let embSinTiled = tiled(embSin, repetitions: [1, 1, 1, 2])
    let embCosTiled = tiled(embCos, repetitions: [1, 1, 1, 2])

    // Reshape x for rotation
    let y = x.reshaped([B, numHeads, N, -1, 2])
    let y1 = y[0..., 0..., 0..., 0..., 0]
    let y2 = y[0..., 0..., 0..., 0..., 1]

    let yRotStacked = stacked([-y2, y1], axis: -1)
    let yRot = yRotStacked.reshaped(x.shape)

    return (x * embCosTiled) + (yRot * embSinTiled)
}

/// Multi-Layer Perceptron
public class MLP: Module {
    let fc1: Linear
    let fc2: Linear
    let act: any Module
    let dropProb: Float

    public init(
        inFeatures: Int,
        hiddenFeatures: Int? = nil,
        outFeatures: Int? = nil,
        useSiLU: Bool = false,
        drop: Float = 0.0
    ) {
        let outFeat = outFeatures ?? inFeatures
        let hiddenFeat = hiddenFeatures ?? inFeatures

        self.fc1 = Linear(inFeat, hiddenFeat)
        self.fc2 = Linear(hiddenFeat, outFeat)
        self.act = useSiLU ? SiLU() : GELU()
        self.dropProb = drop
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var output = fc1(x)
        output = act(output)

        if dropProb > 0 && train {
            let mask = MLXRandom.bernoulli(MLXArray(1.0 - dropProb), output.shape)
            output = output * mask / (1.0 - dropProb)
        }

        output = fc2(output)

        if dropProb > 0 && train {
            let mask = MLXRandom.bernoulli(MLXArray(1.0 - dropProb), output.shape)
            output = output * mask / (1.0 - dropProb)
        }

        return output
    }
}

/// SwiGLU Feed-Forward Network
public class SwiGLUFFN: Module {
    let fc1: Linear
    let fc2: Linear
    let fc3: Linear

    public init(
        inFeatures: Int,
        hiddenFeatures: Int? = nil,
        outFeatures: Int? = nil,
        useSiLU: Bool = true,
        drop: Float = 0.0,
        wideSiLU: Bool = true
    ) {
        let outFeat = outFeatures ?? inFeatures
        var swigluHiddenFeatures = hiddenFeatures ?? inFeatures

        if wideSiLU {
            swigluHiddenFeatures = Int(2 * swigluHiddenFeatures / 3)
            let alignAs = 8
            swigluHiddenFeatures = (swigluHiddenFeatures + alignAs - 1) / alignAs * alignAs
        }

        self.fc1 = Linear(inFeatures, swigluHiddenFeatures)
        self.fc2 = Linear(inFeatures, swigluHiddenFeatures)
        self.fc3 = Linear(swigluHiddenFeatures, outFeat)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x1 = fc1(x)
        let x2 = fc2(x)
        let hidden = silu(x1) * x2
        return fc3(hidden)
    }
}

/// Standard Multi-Head Attention
public class Attention: Module {
    let numHeads: Int
    let scale: Float
    let qkv: Linear
    let proj: Linear
    let attnDropProb: Float
    let projDropProb: Float
    let isCausal: Bool

    public init(
        dim: Int,
        numHeads: Int = 8,
        qkvBias: Bool = false,
        qkScale: Float? = nil,
        attnDrop: Float = 0.0,
        projDrop: Float = 0.0,
        isCausal: Bool = false
    ) {
        self.numHeads = numHeads
        let headDim = dim / numHeads
        self.scale = qkScale ?? (1.0 / sqrt(Float(headDim)))
        self.qkv = Linear(dim, dim * 3, bias: qkvBias)
        self.proj = Linear(dim, dim)
        self.attnDropProb = attnDrop
        self.projDropProb = projDrop
        self.isCausal = isCausal
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXArray? = nil,
        attnMask: MLXArray? = nil
    ) -> MLXArray {
        let B = x.shape[0]
        let N = x.shape[1]
        let C = x.shape[2]

        // Compute QKV
        var qkvOut = qkv(x)
        qkvOut = qkvOut.reshaped([B, N, 3, numHeads, C / numHeads])
        qkvOut = qkvOut.transposed(0, 2, 3, 1, 4)

        let q = qkvOut[0..., 0]
        let k = qkvOut[0..., 1]
        let v = qkvOut[0..., 2]

        // Compute attention scores
        var attn = (q.matmul(k.transposed(0, 1, 3, 2))) * scale

        if let attnMask = attnMask {
            attn = attn + attnMask
        }

        if isCausal {
            let causalMask = tril(ones([N, N]), k: 0)
            let maskValue = MLXArray(-1e9)
            let maskedCausal = MLXArray.where(causalMask .== 0, maskValue, MLXArray(0.0))
            attn = attn + maskedCausal
        }

        attn = softmax(attn, axis: -1)

        if attnDropProb > 0 && train {
            let dropMask = MLXRandom.bernoulli(MLXArray(1.0 - attnDropProb), attn.shape)
            attn = attn * dropMask / (1.0 - attnDropProb)
        }

        // Apply attention to values
        var output = attn.matmul(v)
        output = output.transposed(0, 2, 1, 3)
        output = output.reshaped([B, N, C])
        output = proj(output)

        if projDropProb > 0 && train {
            let dropMask = MLXRandom.bernoulli(MLXArray(1.0 - projDropProb), output.shape)
            output = output * dropMask / (1.0 - projDropProb)
        }

        return output
    }
}

/// RoPE (Rotary Position Embedding) Attention
public class RoPEAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    let qkv: Linear
    let proj: Linear
    let attnDropProb: Float
    let projDropProb: Float
    let dDim: Int
    let hDim: Int
    let wDim: Int
    let gridSize: Int
    let isCausal: Bool

    public init(
        dim: Int,
        numHeads: Int = 8,
        qkvBias: Bool = false,
        qkScale: Float? = nil,
        attnDrop: Float = 0.0,
        projDrop: Float = 0.0,
        gridSize: Int = 14,
        isCausal: Bool = false
    ) {
        self.numHeads = numHeads
        self.headDim = dim / numHeads
        self.scale = qkScale ?? (1.0 / sqrt(Float(headDim)))
        self.qkv = Linear(dim, dim * 3, bias: qkvBias)
        self.proj = Linear(dim, dim)
        self.attnDropProb = attnDrop
        self.projDropProb = projDrop

        // RoPE dimensions
        self.dDim = Int(2 * ((headDim / 3) / 2))
        self.hDim = Int(2 * ((headDim / 3) / 2))
        self.wDim = Int(2 * ((headDim / 3) / 2))
        self.gridSize = gridSize
        self.isCausal = isCausal
    }

    func getFramePos(_ ids: MLXArray, hPatches: Int? = nil, wPatches: Int? = nil) -> MLXArray {
        let tokensPerFrame: Int
        if let h = hPatches, let w = wPatches {
            tokensPerFrame = h * w
        } else {
            tokensPerFrame = gridSize * gridSize
        }
        return ids / tokensPerFrame
    }

    func getHeightPos(_ ids: MLXArray, hPatches: Int? = nil, wPatches: Int? = nil) -> MLXArray {
        let tokensPerFrame: Int
        let tokensPerRow: Int
        if let h = hPatches, let w = wPatches {
            tokensPerFrame = h * w
            tokensPerRow = w
        } else {
            tokensPerFrame = gridSize * gridSize
            tokensPerRow = gridSize
        }
        let frameIds = getFramePos(ids, hPatches: hPatches, wPatches: wPatches)
        let adjustedIds = ids - tokensPerFrame * frameIds
        return adjustedIds / tokensPerRow
    }

    func separatePositions(_ ids: MLXArray, hPatches: Int? = nil, wPatches: Int? = nil) -> (MLXArray, MLXArray, MLXArray) {
        let tokensPerFrame: Int
        let tokensPerRow: Int
        if let h = hPatches, let w = wPatches {
            tokensPerFrame = h * w
            tokensPerRow = w
        } else {
            tokensPerFrame = gridSize * gridSize
            tokensPerRow = gridSize
        }

        let frameIds = getFramePos(ids, hPatches: hPatches, wPatches: wPatches)
        let heightIds = getHeightPos(ids, hPatches: hPatches, wPatches: wPatches)
        let widthIds = (ids - tokensPerFrame * frameIds) - tokensPerRow * heightIds

        return (frameIds, heightIds, widthIds)
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXArray? = nil,
        attnMask: MLXArray? = nil,
        T: Int? = nil,
        hPatches: Int? = nil,
        wPatches: Int? = nil
    ) -> MLXArray {
        let B = x.shape[0]
        let N = x.shape[1]
        let C = x.shape[2]

        // Compute QKV
        var qkvOut = qkv(x)
        qkvOut = qkvOut.reshaped([B, N, 3, numHeads, headDim])
        qkvOut = qkvOut.transposed(0, 2, 3, 1, 4)

        var q = qkvOut[0..., 0]
        var k = qkvOut[0..., 1]
        let v = qkvOut[0..., 2]

        // Get position embeddings
        let dMask: MLXArray
        let hMask: MLXArray
        let wMask: MLXArray

        if let mask = mask {
            let maskExpanded = expandedDimensions(mask, axis: 1)
            let maskRepeated = repeated(maskExpanded, count: numHeads, axis: 1)
            (dMask, hMask, wMask) = separatePositions(maskRepeated, hPatches: hPatches, wPatches: wPatches)
        } else {
            let maskIds = MLXArray(0..<N)
            (dMask, hMask, wMask) = separatePositions(maskIds, hPatches: hPatches, wPatches: wPatches)
        }

        // Apply RoPE rotations
        var s = 0
        let qd = rotateQueriesOrKeys(q[0..., 0..., 0..., s..<(s + dDim)], pos: dMask)
        let kd = rotateQueriesOrKeys(k[0..., 0..., 0..., s..<(s + dDim)], pos: dMask)
        s += dDim

        let qh = rotateQueriesOrKeys(q[0..., 0..., 0..., s..<(s + hDim)], pos: hMask)
        let kh = rotateQueriesOrKeys(k[0..., 0..., 0..., s..<(s + hDim)], pos: hMask)
        s += hDim

        let qw = rotateQueriesOrKeys(q[0..., 0..., 0..., s..<(s + wDim)], pos: wMask)
        let kw = rotateQueriesOrKeys(k[0..., 0..., 0..., s..<(s + wDim)], pos: wMask)
        s += wDim

        // Combine rotated dimensions
        if s < headDim {
            let qr = q[0..., 0..., 0..., s...]
            let kr = k[0..., 0..., 0..., s...]
            q = concatenated([qd, qh, qw, qr], axis: -1)
            k = concatenated([kd, kh, kw, kr], axis: -1)
        } else {
            q = concatenated([qd, qh, qw], axis: -1)
            k = concatenated([kd, kh, kw], axis: -1)
        }

        // Compute attention
        var attn = (q.matmul(k.transposed(0, 1, 3, 2))) * scale
        attn = softmax(attn, axis: -1)

        if attnDropProb > 0 && train {
            let dropMask = MLXRandom.bernoulli(MLXArray(1.0 - attnDropProb), attn.shape)
            attn = attn * dropMask / (1.0 - attnDropProb)
        }

        var output = attn.matmul(v)
        output = output.transposed(0, 2, 1, 3)
        output = output.reshaped([B, N, numHeads * headDim])
        output = proj(output)

        if projDropProb > 0 && train {
            let dropMask = MLXRandom.bernoulli(MLXArray(1.0 - projDropProb), output.shape)
            output = output * dropMask / (1.0 - projDropProb)
        }

        return output
    }
}

/// Transformer Block
public class Block: Module {
    let norm1: LayerNorm
    let attn: any Module
    let norm2: LayerNorm
    let mlp: any Module
    let dropPathProb: Float

    public init(
        dim: Int,
        numHeads: Int,
        mlpRatio: Float = 4.0,
        qkvBias: Bool = false,
        qkScale: Float? = nil,
        drop: Float = 0.0,
        attnDrop: Float = 0.0,
        dropPath: Float = 0.0,
        useSiLU: Bool = false,
        wideSiLU: Bool = true,
        gridSize: Int = 16,
        useRoPE: Bool = false,
        gridDepth: Int = 1
    ) {
        self.norm1 = LayerNorm(dimensions: dim, eps: 1e-6)

        if useRoPE {
            self.attn = RoPEAttention(
                dim: dim,
                numHeads: numHeads,
                qkvBias: qkvBias,
                qkScale: qkScale,
                attnDrop: attnDrop,
                projDrop: drop,
                gridSize: gridSize
            )
        } else {
            self.attn = Attention(
                dim: dim,
                numHeads: numHeads,
                qkvBias: qkvBias,
                qkScale: qkScale,
                attnDrop: attnDrop,
                projDrop: drop
            )
        }

        self.dropPathProb = dropPath
        self.norm2 = LayerNorm(dimensions: dim, eps: 1e-6)

        let mlpHiddenDim = Int(Float(dim) * mlpRatio)

        if useSiLU {
            self.mlp = SwiGLUFFN(
                inFeatures: dim,
                hiddenFeatures: mlpHiddenDim,
                useSiLU: useSiLU,
                wideSiLU: wideSiLU,
                drop: drop
            )
        } else {
            self.mlp = MLP(
                inFeatures: dim,
                hiddenFeatures: mlpHiddenDim,
                useSiLU: useSiLU,
                drop: drop
            )
        }
    }

    func dropPath(_ x: MLXArray, dropProb: Float) -> MLXArray {
        if dropProb == 0.0 || !train {
            return x
        }
        let keepProb = 1.0 - dropProb
        var shape = [x.shape[0]]
        for _ in 1..<x.ndim {
            shape.append(1)
        }
        let randomTensor = MLXRandom.bernoulli(MLXArray(keepProb), shape)
        return x * randomTensor / keepProb
    }

    public func callAsFunction(
        _ x: MLXArray,
        mask: MLXArray? = nil,
        attnMask: MLXArray? = nil,
        T: Int? = nil,
        hPatches: Int? = nil,
        wPatches: Int? = nil
    ) -> MLXArray {
        var output = x

        var y = norm1(output)
        if let ropeAttn = attn as? RoPEAttention {
            y = ropeAttn(y, mask: mask, attnMask: attnMask, T: T, hPatches: hPatches, wPatches: wPatches)
        } else if let stdAttn = attn as? Attention {
            y = stdAttn(y, mask: mask, attnMask: attnMask)
        }
        output = output + dropPath(y, dropProb: dropPathProb)

        y = norm2(output)
        if let swigluMlp = mlp as? SwiGLUFFN {
            y = swigluMlp(y)
        } else if let stdMlp = mlp as? MLP {
            y = stdMlp(y)
        }
        output = output + dropPath(y, dropProb: dropPathProb)

        return output
    }
}

/// Cross Attention mechanism
public class CrossAttention: Module {
    let numHeads: Int
    let headDim: Int
    let scale: Float
    let q: Linear
    let kv: Linear

    public init(dim: Int, numHeads: Int = 12, qkvBias: Bool = false) {
        self.numHeads = numHeads
        self.headDim = dim / numHeads
        self.scale = 1.0 / sqrt(Float(headDim))
        self.q = Linear(dim, dim, bias: qkvBias)
        self.kv = Linear(dim, dim * 2, bias: qkvBias)
    }

    public func callAsFunction(q qInput: MLXArray, x: MLXArray) -> MLXArray {
        let B = qInput.shape[0]
        let Nq = qInput.shape[1]
        let C = qInput.shape[2]
        let Nkv = x.shape[1]

        // Compute query
        var qProj = q(qInput)
        qProj = qProj.reshaped([B, Nq, numHeads, headDim])
        qProj = qProj.transposed(0, 2, 1, 3)

        // Compute key and value
        var kvOut = kv(x)
        kvOut = kvOut.reshaped([B, Nkv, 2, numHeads, headDim])
        kvOut = kvOut.transposed(2, 0, 3, 1, 4)

        let k = kvOut[0]
        let v = kvOut[1]

        // Attention
        var attn = (qProj.matmul(k.transposed(0, 1, 3, 2))) * scale
        attn = softmax(attn, axis: -1)

        // Apply attention to values
        var output = attn.matmul(v)
        output = output.transposed(0, 2, 1, 3)
        output = output.reshaped([B, Nq, C])

        return output
    }
}

/// Cross Attention Block with MLP
public class CrossAttentionBlock: Module {
    let norm1: LayerNorm
    let xattn: CrossAttention
    let norm2: LayerNorm
    let mlp: MLP

    public init(
        dim: Int,
        numHeads: Int,
        mlpRatio: Float = 4.0,
        qkvBias: Bool = false,
        useSiLU: Bool = false
    ) {
        self.norm1 = LayerNorm(dimensions: dim)
        self.xattn = CrossAttention(dim: dim, numHeads: numHeads, qkvBias: qkvBias)
        self.norm2 = LayerNorm(dimensions: dim)

        let mlpHiddenDim = Int(Float(dim) * mlpRatio)
        self.mlp = MLP(inFeatures: dim, hiddenFeatures: mlpHiddenDim, useSiLU: useSiLU)
    }

    public func callAsFunction(q: MLXArray, x: MLXArray) -> MLXArray {
        var output = q

        // Cross attention
        let y = xattn(q: output, x: norm1(x))
        output = output + y

        // MLP
        output = output + mlp(norm2(output))

        return output
    }
}
