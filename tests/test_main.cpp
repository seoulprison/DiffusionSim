#include "diffusion/Analytic.h"
#include "diffusion/Diffusion1D.h"
#include "diffusion/Diffusion2D.h"
#include "diffusion/ThreadPool.h"
#include "diffusion/Tridiagonal.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <atomic>
#include <stdexcept>
#include <vector>

// 라이브러리 이름(diffusion::)을 이 실행 파일 안에서만 생략한다. 헤더에는 쓰지 않는다.
using namespace diffusion;

TEST(Diffusion1D, MatchesHandCalculationForTwoSteps)
{
    Diffusion1D sim(5);
    sim.SetBoundary(1.0, 0.0);

    sim.Step(0.4);
    EXPECT_DOUBLE_EQ(sim.GetValues()[1], 0.4);
    EXPECT_DOUBLE_EQ(sim.GetValues()[2], 0.0);

    sim.Step(0.4);
    EXPECT_NEAR(sim.GetValues()[1], 0.48, 1e-12);
    EXPECT_NEAR(sim.GetValues()[2], 0.16, 1e-12);
}

TEST(Diffusion1D, KeepsBoundaryFixed)
{
    Diffusion1D sim(11);
    sim.SetBoundary(1.0, 0.0);
    for (int i = 0; i < 100; ++i) sim.Step(0.4);

    EXPECT_DOUBLE_EQ(sim.GetValues().front(), 1.0);
    EXPECT_DOUBLE_EQ(sim.GetValues().back(), 0.0);
}

TEST(Diffusion1D, InteriorChangesOverTime)
{
    Diffusion1D sim(101);
    sim.SetBoundary(1.0, 0.0);
    for (int i = 0; i < 2000; ++i) sim.Step(0.4);

    EXPECT_GT(sim.GetValues()[10], 0.5);
}

TEST(Diffusion1D, MatchesAnalyticSolutionInInterior)
{
    const std::size_t n = 101;
    const double dx = 0.01, D = 1.0, r = 0.4;
    const std::size_t steps = 2000;
    const double t = static_cast<double>(steps) * r * dx * dx / D;

    Diffusion1D sim(n);
    sim.SetBoundary(1.0, 0.0);
    for (std::size_t s = 0; s < steps; ++s) sim.Step(r);

    for (std::size_t i = 0; i <= 40; ++i)
    {
        const double x = static_cast<double>(i) * dx;
        const double analytic = Analytic::Predeposition(x, t, D, 1.0);
        EXPECT_NEAR(sim.GetValues()[i], analytic, 1e-4) << "at x = " << x;
    }
}


TEST(Diffusion1D, DivergesWhenRExceedsHalf)
{
    Diffusion1D sim(101);
    sim.SetBoundary(1.0, 0.0);
    for (int i = 0; i < 50; ++i) sim.Step(0.6);

    double maxAbs = 0.0;
    for (const double v : sim.GetValues()) maxAbs = std::max(maxAbs, std::abs(v));
    EXPECT_GT(maxAbs, 100.0);
}


TEST(Diffusion1D, RejectsTooFewCells)
{
    EXPECT_THROW(Diffusion1D(2), std::invalid_argument);
    EXPECT_NO_THROW(Diffusion1D(3));
}

// ===================== Analytic =====================

TEST(Analytic, EqualsSurfaceConcentrationAtSurface)
{
    EXPECT_DOUBLE_EQ(Analytic::Predeposition(0.0, 0.08, 1.0, 1.0), 1.0);
}

TEST(Analytic, DecreasesWithDepth)
{
    EXPECT_GT(Analytic::Predeposition(0.1, 0.08, 1.0, 1.0),
              Analytic::Predeposition(0.2, 0.08, 1.0, 1.0));
}

// ===================== Diffusion2D =====================

namespace
{
    Diffusion2D MakeGrid(std::size_t w, std::size_t h)
    {
        Diffusion2D sim(w, h);
        sim.SetTopWindow(w * 2 / 5, w * 3 / 5, 1.0);
        return sim;
    }
}

// 루프 순서만 다르므로 결과가 비트 단위로 같아야 한다 (4일차 실험의 전제)
TEST(Diffusion2D, ColumnMajorGivesIdenticalResult)
{
    Diffusion2D a = MakeGrid(40, 30);
    Diffusion2D b = MakeGrid(40, 30);
    for (int i = 0; i < 200; ++i)
    {
        a.Step(0.2);
        b.StepColumnMajor(0.2);
    }
    EXPECT_EQ(a.Data(), b.Data());
}

// 스레드 수와 관계없이 결과가 같아야 한다 (5일차: data race가 없다는 증거)
TEST(Diffusion2D, ParallelGivesIdenticalResultForAnyThreadCount)
{
    Diffusion2D reference = MakeGrid(50, 37);   // 행 수가 스레드 수로 나누어떨어지지 않게
    for (int i = 0; i < 100; ++i) reference.Step(0.2);

    for (const unsigned threads : {0u, 1u, 2u, 3u, 4u, 7u, 8u, 100u})
    {
        Diffusion2D sim = MakeGrid(50, 37);
        for (int i = 0; i < 100; ++i) sim.StepParallel(0.2, threads);
        EXPECT_EQ(reference.Data(), sim.Data()) << "threads = " << threads;
    }
}

// 창이 가운데 있으면 좌우 대칭이어야 한다
TEST(Diffusion2D, IsSymmetricForCenteredWindow)
{
    Diffusion2D sim(40, 30);
    sim.SetTopWindow(15, 25, 1.0);   // 40칸 중 가운데 [15, 25)
    for (int i = 0; i < 300; ++i) sim.Step(0.2);

    for (std::size_t y = 0; y < sim.Height(); ++y)
    {
        for (std::size_t x = 0; x < sim.Width(); ++x)
        {
            EXPECT_NEAR(sim.At(x, y), sim.At(sim.Width() - 1 - x, y), 1e-12);
        }
    }
}

// 안정 조건(r ≤ 0.25)에서는 값이 경계값 범위 [0, 1]을 벗어나지 않는다 (최대 원리)
TEST(Diffusion2D, StaysWithinBoundaryRangeWhenStable)
{
    Diffusion2D sim = MakeGrid(60, 60);
    for (int i = 0; i < 2000; ++i) sim.Step(0.25);

    for (const double v : sim.Data())
    {
        EXPECT_GE(v, 0.0);
        EXPECT_LE(v, 1.0);
    }
}

TEST(Diffusion2D, RejectsTooSmallGrid)
{
    EXPECT_THROW(Diffusion2D(2, 10), std::invalid_argument);
    EXPECT_THROW(Diffusion2D(10, 2), std::invalid_argument);
    EXPECT_NO_THROW(Diffusion2D(3, 3));
}

// ===================== [7일차] Tridiagonal (Thomas) =====================

// 손으로 풀 수 있는 3×3 시스템
//  | 2 1 0 |   |x0|   | 4 |
//  | 1 2 1 | · |x1| = | 8 |   → 해: x = (1, 2, 3)
//  | 0 1 2 |   |x2|   | 8 |
TEST(Tridiagonal, SolvesSmallSystemExactly)
{
    const std::vector<double> lower{0.0, 1.0, 1.0};
    const std::vector<double> diag{2.0, 2.0, 2.0};
    const std::vector<double> upper{1.0, 1.0, 0.0};
    const std::vector<double> rhs{4.0, 8.0, 8.0};
    std::vector<double> x(3), scratch(3);

    Tridiagonal::Solve(lower, diag, upper, rhs, x, scratch);

    EXPECT_NEAR(x[0], 1.0, 1e-12);
    EXPECT_NEAR(x[1], 2.0, 1e-12);
    EXPECT_NEAR(x[2], 3.0, 1e-12);
}

// 미지수 1개 (가장 작은 경우)
TEST(Tridiagonal, SolvesSingleUnknown)
{
    const std::vector<double> lower{0.0}, diag{4.0}, upper{0.0}, rhs{2.0};
    std::vector<double> x(1), scratch(1);
    Tridiagonal::Solve(lower, diag, upper, rhs, x, scratch);
    EXPECT_DOUBLE_EQ(x[0], 0.5);
}

TEST(Tridiagonal, RejectsMismatchedSizes)
{
    const std::vector<double> three(3, 1.0);
    std::vector<double> x(2), scratch(3);
    EXPECT_THROW(Tridiagonal::Solve(three, three, three, three, x, scratch), std::invalid_argument);
}

// ===================== [7일차] 암시적 방법 =====================

// r이 0.5를 훨씬 넘어도 발산하지 않고 [0, 1] 안에 머문다 (무조건 안정)
TEST(Diffusion1DImplicit, StaysBoundedForLargeR)
{
    Diffusion1D sim(101);
    sim.SetBoundary(1.0, 0.0);
    for (int i = 0; i < 50; ++i) sim.StepImplicit(40.0);

    for (const double v : sim.GetValues())
    {
        EXPECT_GE(v, -1e-12);
        EXPECT_LE(v, 1.0 + 1e-12);
    }
}

// 큰 Δt로도 해석해에 가깝다 (r = 4, t = 0.08, 내부 구간)
TEST(Diffusion1DImplicit, MatchesAnalyticWithLargeTimeStep)
{
    const double dx = 0.01, D = 1.0, r = 4.0;
    const std::size_t steps = 200;
    const double t = static_cast<double>(steps) * r * dx * dx / D;   // 0.08

    Diffusion1D sim(101);
    sim.SetBoundary(1.0, 0.0);
    for (std::size_t s = 0; s < steps; ++s) sim.StepImplicit(r);

    for (std::size_t i = 0; i <= 40; ++i)
    {
        const double x = static_cast<double>(i) * dx;
        EXPECT_NEAR(sim.GetValues()[i], Analytic::Predeposition(x, t, D, 1.0), 2e-3) << "at x = " << x;
    }
}

// 1차 정확도: Δt를 10배 키우면 오차도 대략 10배 (여유 있게 3~30배 사이로 검사)
TEST(Diffusion1DImplicit, ErrorScalesWithTimeStep)
{
    auto interiorError = [](double r, std::size_t steps)
    {
        const double t = static_cast<double>(steps) * r * 0.01 * 0.01;
        Diffusion1D sim(101);
        sim.SetBoundary(1.0, 0.0);
        for (std::size_t s = 0; s < steps; ++s) sim.StepImplicit(r);

        double maxErr = 0.0;
        for (std::size_t i = 0; i <= 40; ++i)
        {
            const double x = static_cast<double>(i) * 0.01;
            maxErr = std::max(maxErr, std::abs(sim.GetValues()[i] - Analytic::Predeposition(x, t, 1.0, 1.0)));
        }
        return maxErr;
    };

    const double small = interiorError(4.0, 200);   // Δt
    const double large = interiorError(40.0, 20);   // Δt × 10
    EXPECT_GT(large / small, 3.0);
    EXPECT_LT(large / small, 30.0);
}

// 경계값 유지 (명시적과 같은 보장)
TEST(Diffusion1DImplicit, KeepsBoundaryFixed)
{
    Diffusion1D sim(11);
    sim.SetBoundary(1.0, 0.0);
    for (int i = 0; i < 10; ++i) sim.StepImplicit(10.0);
    EXPECT_DOUBLE_EQ(sim.GetValues().front(), 1.0);
    EXPECT_DOUBLE_EQ(sim.GetValues().back(), 0.0);
}

// ===================== [7일차] 마스크 경계 =====================

// 플럭스 0: 마스크 칸 = 바로 아래 칸
TEST(MaskBoundary, ReflectingCopiesValueBelow)
{
    Diffusion2D sim(40, 30);
    sim.SetTopWindow(15, 25, 1.0);
    sim.SetMaskBoundary(MaskBoundary::Reflecting);
    for (int i = 0; i < 200; ++i) sim.Step(0.2);

    for (std::size_t x = 1; x + 1 < sim.Width(); ++x)
    {
        if (x >= 15 && x < 25) continue;   // 창은 1 고정
        EXPECT_DOUBLE_EQ(sim.At(x, 0), sim.At(x, 1)) << "x = " << x;
    }
}

// 마스크가 도펀트를 막으면(Reflecting) 빨아들일 때(Absorbing)보다 마스크 아래 농도가 높다
TEST(MaskBoundary, ReflectingKeepsMoreDopantUnderMask)
{
    Diffusion2D absorbing(40, 30);
    absorbing.SetTopWindow(15, 25, 1.0);

    Diffusion2D reflecting(40, 30);
    reflecting.SetTopWindow(15, 25, 1.0);
    reflecting.SetMaskBoundary(MaskBoundary::Reflecting);

    for (int i = 0; i < 300; ++i)
    {
        absorbing.Step(0.2);
        reflecting.Step(0.2);
    }

    // 창 오른쪽 끝(x=24)에서 3칸 바깥, 표면 바로 아래
    EXPECT_GT(reflecting.At(27, 1), absorbing.At(27, 1));
}

// 다시 Absorbing으로 바꾸면 마스크 칸이 0으로 돌아온다
TEST(MaskBoundary, SwitchingBackToAbsorbingResetsMaskCells)
{
    Diffusion2D sim(40, 30);
    sim.SetTopWindow(15, 25, 1.0);
    sim.SetMaskBoundary(MaskBoundary::Reflecting);
    for (int i = 0; i < 100; ++i) sim.Step(0.2);

    sim.SetMaskBoundary(MaskBoundary::Absorbing);
    EXPECT_DOUBLE_EQ(sim.At(27, 0), 0.0);
}

// 경계 방식이 바뀌어도 세 가지 계산 방식의 결과는 같아야 한다
TEST(MaskBoundary, AllStepVariantsAgreeWithReflecting)
{
    auto make = []
    {
        Diffusion2D sim(50, 37);
        sim.SetTopWindow(20, 30, 1.0);
        sim.SetMaskBoundary(MaskBoundary::Reflecting);
        return sim;
    };

    Diffusion2D a = make(), b = make(), c = make();
    for (int i = 0; i < 100; ++i)
    {
        a.Step(0.2);
        b.StepColumnMajor(0.2);
        c.StepParallel(0.2, 3u);
    }
    EXPECT_EQ(a.Data(), b.Data());
    EXPECT_EQ(a.Data(), c.Data());
}

// ===================== [8일차] ThreadPool =====================

// 모든 일감이 정확히 한 번씩 실행된다
TEST(ThreadPool, RunsEveryTaskExactlyOnce)
{
    ThreadPool pool(4);
    std::vector<std::atomic<int>> counts(1000);

    pool.ParallelFor(counts.size(), [&](std::size_t i) { counts[i].fetch_add(1); });

    for (const auto& c : counts) EXPECT_EQ(c.load(), 1);
}

// 같은 풀을 여러 번 재사용해도 문제없다 (풀의 존재 이유)
TEST(ThreadPool, CanBeReusedManyTimes)
{
    ThreadPool pool(3);
    std::atomic<int> total{0};
    for (int round = 0; round < 500; ++round)
    {
        pool.ParallelFor(7, [&](std::size_t) { total.fetch_add(1); });
    }
    EXPECT_EQ(total.load(), 500 * 7);
}

TEST(ThreadPool, HandlesZeroTasksAndZeroThreads)
{
    ThreadPool pool(0);   // 0 → 1개로 취급
    EXPECT_EQ(pool.Size(), 1u);
    pool.ParallelFor(0, [](std::size_t) {});   // 바로 돌아와야 함 (멈추면 테스트가 끝나지 않음)
    SUCCEED();
}

// 풀 버전도 단일 스레드와 비트 단위로 같은 결과
TEST(Diffusion2D, PoolParallelGivesIdenticalResult)
{
    Diffusion2D reference = MakeGrid(50, 37);
    for (int i = 0; i < 100; ++i) reference.Step(0.2);

    for (const unsigned threads : {1u, 2u, 3u, 8u})
    {
        ThreadPool pool(threads);
        Diffusion2D sim = MakeGrid(50, 37);
        for (int i = 0; i < 100; ++i) sim.StepParallel(0.2, pool);
        EXPECT_EQ(reference.Data(), sim.Data()) << "threads = " << threads;
    }
}
