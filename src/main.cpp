// 1D 선확산 실험
//
// 명시적·암시적 방법으로 같은 문제를 풀고, 해석해(erfc)와 비교한 결과를 CSV로 저장한다.
// 출력 CSV 열: x, numerical, analytic, error

#include "diffusion/SimParams.h"
#include "diffusion/Diffusion1D.h"
#include "diffusion/Analytic.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <string>

// 라이브러리 이름(diffusion::)을 이 실행 파일 안에서만 생략한다. 헤더에는 쓰지 않는다.
using namespace diffusion;

namespace
{
    const char* SchemeName(Scheme scheme)
    {
        return scheme == Scheme::ExplicitFTCS ? "explicit" : "implicit";
    }

    /// 실험 1회: 시뮬레이션 → 해석해 비교 → CSV 저장 → 요약 출력
    /// @return 파일 저장에 실패하면 false (종료 코드는 호출한 쪽이 결정)
    bool RunSimulation(const SimParams& params, const std::string& outputFile)
    {
        Diffusion1D sim(params.cellCount);
        sim.SetBoundary(1.0, 0.0);

        const auto start = std::chrono::steady_clock::now();
        for (std::size_t step = 0; step < params.stepCount; ++step)
        {
            if (params.scheme == Scheme::ExplicitFTCS)
            {
                sim.Step(params.r);
            }
            else
            {
                sim.StepImplicit(params.r);
            }
        }
        const auto end = std::chrono::steady_clock::now();
        const double elapsedMs = std::chrono::duration<double, std::milli>(end - start).count();

        const double t = static_cast<double>(params.stepCount) * params.Dt();

        std::ofstream file(outputFile);
        if (!file)
        {
            std::cerr << "Error: cannot open " << outputFile << '\n';
            return false;
        }

        file << "x,numerical,analytic,error\n";

        // 오차를 두 구간으로 나눠 집계한다.
        // - 전체: 오른쪽 경계(유한 막대 vs 반무한 해석해)의 모델 차이가 지배
        // - x ≤ 0.4: 경계 영향이 작아 순수한 이산화 오차에 가까움
        double maxError = 0.0;
        double maxErrorX = 0.0;
        double maxInteriorError = 0.0;

        const auto& values = sim.GetValues();
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            const double x = static_cast<double>(i) * params.dx;
            const double numerical = values[i];
            const double analytic = Analytic::Predeposition(x, t, params.diffusivity, 1.0);
            const double error = std::abs(numerical - analytic);

            file << x << ',' << numerical << ',' << analytic << ',' << error << '\n';

            if (error > maxError)
            {
                maxError = error;
                maxErrorX = x;
            }
            if (x <= 0.4 && error > maxInteriorError)
            {
                maxInteriorError = error;
            }
        }

        std::cout << "Saved " << outputFile
                  << " (" << SchemeName(params.scheme)
                  << ", r = " << params.r
                  << ", steps = " << params.stepCount
                  << ", t = " << t
                  << ", interior max error = " << maxInteriorError
                  << ", max error = " << maxError << " at x = " << maxErrorX
                  << ", " << elapsedMs << " ms)\n";

        return true;
    }
}

int main()
{
    // 명시적, 안정 조건 (r = 0.4)
    SimParams stable;
    if (!RunSimulation(stable, "result_stable.csv")) return 1;

    // 명시적, 불안정 조건 (r = 0.6 > 0.5 → 발산)
    // 진동 성분이 단계마다 최대 |1 − 4r| = 1.4배 커지므로 50단계로 제한한다.
    SimParams unstable;
    unstable.r = 0.6;
    unstable.stepCount = 50;
    if (!RunSimulation(unstable, "result_unstable.csv")) return 1;

    // 암시적: 같은 최종 시간 t = 0.08을 더 큰 Δt로 계산
    //   r = 4  → Δt ×10  → 200단계
    //   r = 40 → Δt ×100 → 20단계 (명시적이었다면 즉시 발산하는 값)
    SimParams implicit4;
    implicit4.scheme = Scheme::ImplicitBackwardEuler;
    implicit4.r = 4.0;
    implicit4.stepCount = 200;
    if (!RunSimulation(implicit4, "result_implicit_r4.csv")) return 1;

    SimParams implicit40;
    implicit40.scheme = Scheme::ImplicitBackwardEuler;
    implicit40.r = 40.0;
    implicit40.stepCount = 20;
    if (!RunSimulation(implicit40, "result_implicit_r40.csv")) return 1;

    // 암시적, 명시적과 같은 Δt (r = 0.4): 두 방법의 정확도를 같은 조건에서 비교
    SimParams implicitSmall;
    implicitSmall.scheme = Scheme::ImplicitBackwardEuler;
    if (!RunSimulation(implicitSmall, "result_implicit_r04.csv")) return 1;

    return 0;
}
