# =============================================================================
# The pose arm's disambiguation (PlanarPoseDisambiguation): its selection is
# VisualGeometryToolkitEstimation's LikelihoodRatioSelection with both options
# on (stop_on_failed_first, undecided_keeps_later). The arm the corpus never
# reaches, stated: a seed whose own refine finds no model is kept, and its
# reflection is not refined. (The undecided comparison, a NaN difference of the
# branches' qualities, is Estimation's tested rule.)
# =============================================================================
using Test, StaticArrays
using Rotations: RotMatrix, RotXYZ
import VisualGeometryToolkitCore as VgtkCore
using VisualGeometryToolkitCore: CameraModel, LogicalIntrinsics, CameraCalibrationMat, px, BoundedCamera, Size2, Rect,
    Point2, Point3, EuclideanMap, Vec3, project, solve, RefineProblem, CameraExtrinsics, found_model, Irls, TLSShape,
    StudentTUniformScoring, Predictive, JeffreysPrior, FlatLabelPrior
using VisualGeometryToolkitEstimation: AbsolutePoseProblem, LocalOptimization
using BlobBoards: PlanarPoseDisambiguation

@testset "pose disambiguation: a seed whose refine finds no model is kept, its reflection not refined" begin
    cam = BoundedCamera(CameraModel(LogicalIntrinsics(CameraCalibrationMat(950.0px, [1000.0px, 700.0px]))), Size2(2000, 1400))
    R = RotMatrix(RotXYZ(0.5, -0.3, 0.2)); t = Vec3{Float64}(10.0, -20.0, 900.0)
    pose = CameraExtrinsics(EuclideanMap(R, t))
    # every board point on one line: the predictive scorer has no solver covariance on the seed's consensus
    src = [Point3{Float64}(x, 0.5x, 0.0) for x in -100.0:10.0:100.0]
    dst = [Point2{Float64}(project(cam, R * SVector(p[1], p[2], p[3]) + t)...) for p in src]
    f = AbsolutePoseProblem(VgtkCore.model(cam), src .=> dst)
    lo = LocalOptimization(Irls{TLSShape}();
                           scoring = StudentTUniformScoring{Predictive}(f, 5.0; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior()))
    @test !found_model(solve(RefineProblem(f, pose, (; extent = Rect(-100.0, -100.0, 200.0, 200.0))), lo))
    r = solve(RefineProblem(f, pose, (; extent = Rect(-100.0, -100.0, 200.0, 200.0), mirror_center = SVector(0.0, 0.0, 0.0))),
              PlanarPoseDisambiguation(lo))
    @test r.metadata.separation > PlanarPoseDisambiguation(lo).min_separation          # past the gate: the seed was refined
    @test r.metadata.selected == 0 && length(r.metadata.candidates) == 1 && !found_model(only(r.metadata.candidates))
    @test r.u === pose && r.stop_rule === VgtkCore.SeedKept && VgtkCore.successful_retcode(r)
end
