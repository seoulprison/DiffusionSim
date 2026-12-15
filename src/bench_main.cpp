// [4·5일차] 성능 측정 프로그램
//  실험 1: 루프 순서 (row-major vs column-major) × 격자 크기  → 캐시 효과
//  실험 2: 스레드 수 (1, 2, 4, ...)                         → 병렬화 효과
// ⚠️ 반드시 Release 빌드로 실행할 것 (Debug는 최적화가 꺼져 있어 측정이 의미 없음)

#include "Diffusion2D.h"

#include <algorithm>   // std::max
#include <chrono>
#include <cmath>       // std::abs
#include <cstddef>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>      // std::thread::hardware_concurrency
#include <vector>

namespace
{
    constexpr double R = 0.2;

    // 격자 크기와 관계없이 총 계산량(칸 × 단계)을 비슷하게 맞춘다
    // → 크기별 "칸당 시간"을 공정하게 비교하기 위함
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

    // 함수 f를 실행하고 걸린 시간을 ms로 돌려준다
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

    // ===== 실험 1: 루프 순서 =====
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

            // 순서만 바꿨으므로 결과는 비트 단위로 같아야 한다
            const double diff = MaxDiff(rowSim.Data(), colSim.Data());

            std::cout << n << " | " << steps << " | " << rowMs << " | " << colMs
                      << " | x" << colMs / rowMs << " | " << diff << '\n';

            csv << "loop_order," << n << ",row_major," << steps << ',' << rowMs << ','
                << rowMs * 1.0e6 / cellUpdates << '\n';
            csv << "loop_order," << n << ",column_major," << steps << ',' << colMs << ','
                << colMs * 1.0e6 / cellUpdates << '\n';
        }
    }

    // ===== 실험 2: 스레드 수 =====
    void BenchThreads(std::ofstream& csv, std::size_t n)
    {
        const std::size_t steps = StepsFor(n);
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());

        std::vector<unsigned> counts;
        for (unsigned t = 1; t <= hw; t *= 2) counts.push_back(t);
        if (counts.back() != hw) counts.push_back(hw);

        std::cout << "\n[Threads] size " << n << ", steps " << steps
                  << ", hardware_concurrency = " << hw << '\n';
        std::cout << "threads | ms | speedup | max diff vs single\n";

        Diffusion2D reference = MakeGrid(n);
        const double baseMs = MeasureMs([&] { for (std::size_t s = 0; s < steps; ++s) reference.Step(R); });

        for (const unsigned t : counts)
        {
            Diffusion2D sim = MakeGrid(n);
            const double ms = MeasureMs([&] { for (std::size_t s = 0; s < steps; ++s) sim.StepParallel(R, t); });
            const double diff = MaxDiff(reference.Data(), sim.Data());

            std::cout << t << " | " << ms << " | x" << baseMs / ms << " | " << diff << '\n';
            csv << "threads_" << n << ',' << n << ',' << t << ',' << steps << ',' << ms << ','
                << ms * 1.0e6 / (static_cast<double>((n - 2) * (n - 2)) * static_cast<double>(steps)) << '\n';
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
    BenchThreads(csv, 256);    // 작은 격자: 스레드 생성 비용이 상대적으로 큼
    BenchThreads(csv, 1024);   // 큰 격자: 병렬화 효과가 잘 드러남

    std::cout << "\nSaved bench_result.csv\n";
    return 0;
}
