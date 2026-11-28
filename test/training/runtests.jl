# The training extension (BlobBoardsTrainingExt): it loads with its seven trigger packages, and its TrainingConfig,
# OPTIMIZER_TAGS, the Optimisers rule types and the descriptor network behave as documented. Not part of
# test/runtests.jl (its triggers are not test/ deps): run as test/training/README.md says.
using Test
using Lux, Optimisers, Enzyme, Reactant, NNlib, TensorBoardLogger, Zygote
using BlobBoards
import VisualGeometryToolkitCore as VgtkCore
using Optimisers: AdamW, Momentum, OptimiserChain, WeightDecay
using Random

ext = Base.get_extension(BlobBoards, :BlobBoardsTrainingExt)
@testset "BlobBoardsTrainingExt" begin
    @test ext !== nothing
    T = ext.TrainingConfig
    @testset "TrainingConfig" begin
        c = T()
        @test c.optimizer === AdamW && c.lr == 1.0e-3 && c.weight_decay == 1.0e-4
        @test ext.batch_size(c) == 64 * 8 + 512
        m = T(; optimizer = Momentum, lr = 0.01, weight_decay = 0.0)
        @test m.optimizer === Momentum
        @test_throws Exception T(; optimizer = :adamw)          # a Symbol is no rule type
        @test_throws Exception T(; optimizer = Optimisers.Adam)  # a rule outside the two
    end
    @testset "OPTIMIZER_TAGS" begin
        R = ext.OPTIMIZER_TAGS
        @test R["adam_w"] === AdamW && R["momentum"] === Momentum
        @test VgtkCore.tag_of(R, AdamW) == "adam_w" && VgtkCore.tag_of(R, Momentum) == "momentum"
        for (old, new) in ("adamw" => "adam_w", "sgd" => "momentum")
            e = try R[old]; nothing catch err; err end
            @test e isa ArgumentError && occursin(new, e.msg)
        end
        @test_throws ArgumentError R["adam"]
        @test isempty(VgtkCore.tag_rule_violations(R))
        @test any(p -> last(p) === R, VgtkCore.tag_registries(ext))   # name => registry pairs
    end
    @testset "the rule types" begin
        a = ext._make_optimizer(T())
        @test a isa AdamW && a.eta == 1.0f-3 && a.lambda == 1.0f-4
        m = ext._make_optimizer(T(; optimizer = Momentum, lr = 0.01, weight_decay = 1.0e-3))
        @test m isa OptimiserChain && m.opts[1] isa Momentum && m.opts[1].eta == 0.01f0 && m.opts[1].rho == 0.9f0
        @test m.opts[2] isa WeightDecay && m.opts[2].lambda == 1.0f-3
        # the rules run: one update of a small parameter vector
        for rule in (a, m)
            st = Optimisers.setup(rule, Float32[1, 2, 3])
            _, x = Optimisers.update(st, Float32[1, 2, 3], Float32[0.1, 0.1, 0.1])
            @test all(isfinite, x) && x != Float32[1, 2, 3]
        end
    end
    @testset "the model builds from the config" begin
        net = ext.BlobDescriptorNetwork(T(; patch_size = 32, descriptor_dim = 16))
        ps, st = Lux.setup(Random.Xoshiro(1), net)
        @test ps isa NamedTuple
    end
end
