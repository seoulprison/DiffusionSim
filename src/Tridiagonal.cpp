#include "diffusion/Tridiagonal.h"

#include <cstddef>
#include <stdexcept>

namespace diffusion
{

namespace Tridiagonal
{
    void Solve(std::span<const double> lower,
               std::span<const double> diag,
               std::span<const double> upper,
               std::span<const double> rhs,
               std::span<double> solution,
               std::span<double> scratch)
    {
        const std::size_t n = diag.size();
        if (n == 0 || lower.size() != n || upper.size() != n || rhs.size() != n
            || solution.size() != n || scratch.size() != n)
        {
            throw std::invalid_argument("Tridiagonal::Solve: all spans must have the same non-zero size");
        }

        // 추가 메모리 없이 풀기 위해, scratch에 정규화된 위 대각(c')을,
        // solution에 정규화된 우변(d')을 임시로 저장한다.
        std::span<double> cPrime = scratch;
        std::span<double> dPrime = solution;

        // 전진 소거: 아래 대각을 소거해 상삼각 형태로 만든다.
        cPrime[0] = upper[0] / diag[0];
        dPrime[0] = rhs[0] / diag[0];

        for (std::size_t i = 1; i < n; ++i)
        {
            const double denom = diag[i] - lower[i] * cPrime[i - 1];
            cPrime[i] = (i + 1 < n) ? upper[i] / denom : 0.0;
            dPrime[i] = (rhs[i] - lower[i] * dPrime[i - 1]) / denom;
        }

        // 후진 대입: 마지막 미지수부터 거꾸로 확정한다.
        // solution[n-1]은 이미 dPrime[n-1]과 같으므로 n-2부터 시작한다.
        for (std::size_t i = n - 1; i-- > 0;)
        {
            solution[i] = dPrime[i] - cPrime[i] * solution[i + 1];
        }
    }
}

} // namespace diffusion
