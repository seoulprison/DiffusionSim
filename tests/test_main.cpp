// [6일차] 단위 테스트 (GoogleTest)
// 각 테스트는 "무엇을 보장하는가"를 이름으로 드러낸다

#include "Analytic.h"
#include "Diffusion1D.h"
#include "Diffusion2D.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

// ===================== Diffusion1D =====================

// 손계산과 일치하는가 (2일차 설명에서 직접 계산한 값)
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

// 경계값이 반복 후에도 고정되어 있는가 (swap 누락 같은 버그를 잡는다)
TEST(Diffusion1D, KeepsBoundaryFixed)
{
    Diffusion1D sim(11);
    sim.SetBoundary(1.0, 0.0);
    for (int i = 0; i < 100; ++i) sim.Step(0.4);

    EXPECT_DOUBLE_EQ(sim.GetValues().front(), 1.0);
    EXPECT_DOUBLE_EQ(sim.GetValues().back(), 0.0);
}

// 시간이 실제로 흐르는가 (1일차의 swap 누락 버그 재발 방지)
TEST(Diffusion1D, InteriorChangesOverTime)
{
    Diffusion1D sim(101);
    sim.SetBoundary(1.0, 0.0);
    for (int i = 0; i < 2000; ++i) sim.Step(0.4);

    EXPECT_GT(sim.GetValues()[10], 0.5);   // x = 0.1 → 약 0.8 (2일차 결과)
}

// 해석해와 비교: 경계 영향이 작은 내부(x ≤ 0.4)에서 오차가 작은가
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

// r > 0.5에서 발산하는가 (안정 조건이 실제로 의미가 있음을 문서화)
TEST(Diffusion1D, DivergesWhenRExceedsHalf)
{
    Diffusion1D sim(101);
    sim.SetBoundary(1.0, 0.0);
    for (int i = 0; i < 50; ++i) sim.Step(0.6);

    double maxAbs = 0.0;
    for (const double v : sim.GetValues()) maxAbs = std::max(maxAbs, std::abs(v));
    EXPECT_GT(maxAbs, 100.0);
}

// 잘못된 크기는 생성 시점에 거부되는가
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
