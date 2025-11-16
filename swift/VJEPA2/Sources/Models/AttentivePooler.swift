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

/// Attentive Pooler for MLX Swift
public class AttentivePooler: Module {
    public var queryTokens: MLXArray
    public let crossAttentionBlock: any Module
    public let blocks: [Block]
    public let initStd: Float
    public let completeBlock: Bool

    public init(
        numQueries: Int = 1,
        embedDim: Int = 768,
        numHeads: Int = 12,
        mlpRatio: Float = 4.0,
        depth: Int = 1,
        initStd: Float = 0.02,
        qkvBias: Bool = true,
        completeBlock: Bool = true
    ) {
        self.initStd = initStd
        self.completeBlock = completeBlock

        // Initialize query tokens with truncated normal
        self.queryTokens = truncNormal([1, numQueries, embedDim], std: initStd)

        // Create cross-attention block
        if completeBlock {
            self.crossAttentionBlock = CrossAttentionBlock(
                dim: embedDim,
                numHeads: numHeads,
                mlpRatio: mlpRatio,
                qkvBias: qkvBias
            )
        } else {
            self.crossAttentionBlock = CrossAttention(
                dim: embedDim,
                numHeads: numHeads,
                qkvBias: qkvBias
            )
        }

        // Create additional blocks if depth > 1
        var blocksList: [Block] = []
        if depth > 1 {
            for _ in 0..<(depth - 1) {
                let block = Block(
                    dim: embedDim,
                    numHeads: numHeads,
                    mlpRatio: mlpRatio,
                    qkvBias: qkvBias
                )
                blocksList.append(block)
            }
        }
        self.blocks = blocksList
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var output = x

        // Process through blocks if any
        for block in blocks {
            output = block(output)
        }

        // Broadcast query tokens for batch
        let batchSize = output.shape[0]
        let numQueries = queryTokens.shape[1]
        let embedDim = queryTokens.shape[2]

        var q = broadcast(queryTokens, to: [batchSize, numQueries, embedDim])

        // Apply cross-attention
        if let crossAttnBlock = crossAttentionBlock as? CrossAttentionBlock {
            q = crossAttnBlock(q: q, x: output)
        } else if let crossAttn = crossAttentionBlock as? CrossAttention {
            q = crossAttn(q: q, x: output)
        }

        return q
    }
}

/// Attentive Classifier for MLX Swift
public class AttentiveClassifier: Module {
    public let pooler: AttentivePooler
    public let linear: Linear

    public init(
        embedDim: Int = 768,
        numHeads: Int = 12,
        mlpRatio: Float = 4.0,
        depth: Int = 1,
        initStd: Float = 0.02,
        qkvBias: Bool = true,
        numClasses: Int = 1000,
        completeBlock: Bool = true
    ) {
        self.pooler = AttentivePooler(
            numQueries: 1,
            embedDim: embedDim,
            numHeads: numHeads,
            mlpRatio: mlpRatio,
            depth: depth,
            initStd: initStd,
            qkvBias: qkvBias,
            completeBlock: completeBlock
        )
        self.linear = Linear(embedDim, numClasses, bias: true)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Pool with attentive pooler: (batch, N, embedDim) -> (batch, 1, embedDim)
        var output = pooler(x)

        // Extract the single query token: (batch, 1, embedDim) -> (batch, embedDim)
        output = output[0..., 0, 0...]

        // Apply linear classification head: (batch, embedDim) -> (batch, numClasses)
        output = linear(output)

        return output
    }
}
