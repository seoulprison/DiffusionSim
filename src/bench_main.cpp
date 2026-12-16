// 2D 솔버 성능 측정
//
// 실험 1. 순회 순서(행 우선 vs 열 우선) × 격자 크기 → 캐시 효과
// 실험 2. 스레드 수 × 병렬화 방식(매 단계 생성 vs 스레드 풀) → 병렬화 효과와 동기화 비용
//
// 결과는 콘솔과 bench_result.csv에 기록한다.
// 최적화가 꺼진 Debug 빌드에서는 측정값이 의미가 없으므로 Release 빌드로 실행한다.

#include "diffusion/Diffusion2D.h"
#include "diffusion/ThreadPool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

// 라이브러리 이름(diffusion::)을 이 실행 파일 안에서만 생략한다. 헤더에는 쓰지 않는다.
using namespace diffusion;

namespace
{
    constexpr double R = 0.2;

    // 격자 크기와 관계없이 총 계산량(칸 수 × 단계 수)을 비슷하게 맞춰
    // 크기별 칸당 처리 시간을 같은 조건에서 비교한다.
    constexpr double TargetCellUpdates = 4.0e8;

    std::size_t StepsFor(std::size_t n)
    {
        const double cells = static_cast<double>(n) * static_cast<double>(n);
        return std::max<std::size_t>(1, static_cast<std::size_t>(TargetCellUpdates / cells));
    }

    Diffusion2D MakeGrid(std::size_t n)
    {
        Diffusion2D sim(n, n);
        sim.SetTopWindow(n * 2 / 5, n * 3 / 5, 1.0);
        return sim;
    }

    /// f를 한 번 실행하는 데 걸린 시간(ms)
    template <typename Func>
    double MeasureMs(Func&& f)
    {
        const auto start = std::chrono::steady_clock::now();
        f();
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    }

    double MaxDiff(const std::vector<double>& a, const std::vector<double>& b)
    {
        double maxDiff = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i)
        {
            maxDiff = std::max(maxDiff, std::abs(a[i] - b[i]));
        }
        return maxDiff;
    }

    // 실험 1. 순회 순서
    void BenchLoopOrder(std::ofstream& csv)
    {
        std::cout << "\n[Loop order] size | steps | row-major ms | col-major ms | ratio | max diff\n";
        csv << "experiment,size,variant,steps,ms,ns_per_cell\n";

        for (const std::size_t n : {64, 128, 256, 512, 1024, 2048})
        {
            const std::size_t steps = StepsFor(n);
            const double cellUpdates = static_cast<double>((n - 2) * (n - 2)) * static_cast<double>(steps);

            Diffusion2D rowSim = MakeGrid(n);
            Diffusion2D colSim = MakeGrid(n);

            const double rowMs = MeasureMs([&] { for (std::size_t s = 0; s < steps; ++s) rowSim.Step(R); });
            const double colMs = MeasureMs([&] { for (std::size_t s = 0; s < steps; ++s) colSim.StepColumnMajor(R); });

            // 계산 순서만 다르므로 결과는 비트 단위로 같아야 한다 (max diff = 0).
            const double diff = MaxDiff(rowSim.Data(), colSim.Data());

            std::cout << n << " | " << steps << " | " << rowMs << " | " << colMs
                      << " | x" << colMs / rowMs << " | " << diff << '\n';

            csv << "loop_order," << n << ",row_major," << steps << ',' << rowMs << ','
                << rowMs * 1.0e6 / cellUpdates << '\n';
            csv << "loop_order," << n << ",column_major," << steps << ',' << colMs << ','
                << colMs * 1.0e6 / cellUpdates << '\n';
        }
    }

    // 실험 2. 스레드 수 × 병렬화 방식
    void BenchThreads(std::ofstream& csv, std::size_t n)
    {
        const std::size_t steps = StepsFor(n);
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());

        std::vector<unsigned> counts;
        for (unsigned t = 1; t <= hw; t *= 2) counts.push_back(t);
        if (counts.back() != hw) counts.push_back(hw);

        std::cout << "\n[Threads] size " << n << ", steps " << steps
                  << ", hardware_concurrency = " << hw << '\n';
        std::cout << "threads | spawn ms | pool ms | spawn speedup | pool speedup | max diff\n";

        Diffusion2D reference = MakeGrid(n);
        const double baseMs = MeasureMs([&] { for (std::size_t s = 0; s < steps; ++s) reference.Step(R); });

        for (const unsigned t : counts)
        {
            // 매 단계 스레드 생성·종료
            Diffusion2D spawnSim = MakeGrid(n);
            const double spawnMs = MeasureMs([&] { for (std::size_t s = 0; s < steps; ++s) spawnSim.StepParallel(R, t); });

            // 스레드 풀 (풀 생성 시간은 측정에서 제외)
            ThreadPool pool(t);
            Diffusion2D poolSim = MakeGrid(n);
            const double poolMs = MeasureMs([&] { for (std::size_t s = 0; s < steps; ++s) poolSim.StepParallel(R, pool); });

            const double diff = std::max(MaxDiff(reference.Data(), spawnSim.Data()),
                                         MaxDiff(reference.Data(), poolSim.Data()));

            std::cout << t << " | " << spawnMs << " | " << poolMs
                      << " | x" << baseMs / spawnMs << " | x" << baseMs / poolMs
                      << " | " << diff << '\n';

            const double cellUpdates = static_cast<double>((n - 2) * (n - 2)) * static_cast<double>(steps);
            csv << "threads_spawn," << n << ',' << t << ',' << steps << ',' << spawnMs << ','
                << spawnMs * 1.0e6 / cellUpdates << '\n';
            csv << "threads_pool," << n << ',' << t << ',' << steps << ',' << poolMs << ','
                << poolMs * 1.0e6 / cellUpdates << '\n';
        }
    }
}

int main()
{
    std::ofstream csv("bench_result.csv");
    if (!csv)
    {
        std::cerr << "Error: cannot open bench_result.csv\n";
        return 1;
    }

    BenchLoopOrder(csv);
    BenchThreads(csv, 128);    // 작은 격자: 단계 수가 많아 스레드 관리·동기화 비용이 두드러짐
    BenchThreads(csv, 1024);   // 큰 격자: 단계당 계산량이 커서 병렬화 효과가 드러남

    std::cout << "\nSaved bench_result.csv\n";
    return 0;
}
