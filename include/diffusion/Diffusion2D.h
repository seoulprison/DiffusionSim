#pragma once
#include <cstddef>
#include <vector>

namespace diffusion
{

class ThreadPool;

/// 위쪽 경계 중 마스크(창이 아닌 부분)의 경계 조건
enum class MaskBoundary
{
    Absorbing,    ///< 농도 0 고정 (디리클레). 마스크가 도펀트를 흡수하는 것처럼 동작
    Reflecting    ///< 플럭스 0 (노이만). 산화막 마스크처럼 도펀트의 통과를 막음
};

/// 2차원 확산 방정식 솔버 (마스크 창을 통한 확산)
///
/// 위쪽 경계(y = 0)의 일부 구간(창)만 농도를 고정하고, 나머지 경계는
/// 농도 0으로 둔다. 창 아래로 퍼지는 확산과 마스크 아래로의 측면 확산을 계산한다.
///
/// 데이터는 하나의 연속된 std::vector에 행 우선(row-major, index = y·width + x)으로 저장한다.
/// 행마다 따로 할당하는 vector<vector>보다 메모리가 연속적이어서 캐시 효율이 좋다.
class Diffusion2D
{
public:
    /// 모든 칸을 0으로 초기화한다.
    /// @throws std::invalid_argument  가로 또는 세로가 3 미만
    explicit Diffusion2D(std::size_t gridWidth, std::size_t gridHeight);

    /// 위쪽 경계의 [xBegin, xEnd) 구간을 value로 고정한다 (마스크 창).
    /// xEnd가 가로 크기를 넘으면 잘라서 적용한다.
    void SetTopWindow(std::size_t xBegin, std::size_t xEnd, double value);

    /// 마스크 경계 조건을 설정한다. 기본값은 Absorbing.
    /// Absorbing으로 바꾸면 마스크 칸의 값을 0으로 되돌린다.
    void SetMaskBoundary(MaskBoundary mode);
    MaskBoundary GetMaskBoundary() const { return maskBoundary; }

    /// 명시적 FTCS로 한 단계 진행한다 (단일 스레드). O(width·height)
    ///
    /// 2D에서는 자기 자신의 가중치가 1 − 4r이므로 안정 조건은 r ≤ 0.25.
    void Step(double r);

    /// Step과 결과가 완전히 같고 순회 순서만 열 우선인 버전 (캐시 성능 비교용)
    ///
    /// 안쪽 루프가 한 번 돌 때마다 메모리를 width칸씩 건너뛰므로 캐시 적중률이 낮다.
    void StepColumnMajor(double r);

    /// 내부 행을 threadCount개 구간으로 나눠 병렬로 계산한다.
    /// 호출할 때마다 스레드를 생성·종료한다. threadCount가 0이면 1로 취급한다.
    void StepParallel(double r, unsigned threadCount);

    /// 미리 생성된 스레드 풀로 내부 행을 나눠 병렬로 계산한다.
    /// 스레드 생성 비용 없이 반복 호출할 수 있다.
    void StepParallel(double r, ThreadPool& pool);

    double At(std::size_t x, std::size_t y) const { return current[Index(x, y)]; }
    std::size_t Width() const { return width; }
    std::size_t Height() const { return height; }

    /// 전체 격자 데이터 (계산 방식 간 결과 비교용)
    const std::vector<double>& Data() const { return current; }

private:
    /// (x, y) → 1차원 인덱스
    std::size_t Index(std::size_t x, std::size_t y) const { return y * width + x; }

    /// 행 [yBegin, yEnd)의 내부 칸을 계산해 next에 쓴다.
    /// 모든 Step 계열 함수가 공유하는 계산 본체.
    void StepRows(double r, std::size_t yBegin, std::size_t yEnd);

    /// next에 마스크 경계 조건을 적용한다. 내부 계산이 모두 끝난 뒤, 교체 직전에 호출한다.
    void ApplyMaskBoundary();

    /// 위쪽 경계에서 창이 아닌 칸인가 (좌우 모서리 칸은 옆 경계에 속하므로 제외)
    bool IsMaskCell(std::size_t x) const;

    std::size_t width;
    std::size_t height;
    std::vector<double> current;
    std::vector<double> next;

    std::size_t windowBegin = 0;
    std::size_t windowEnd = 0;
    MaskBoundary maskBoundary = MaskBoundary::Absorbing;
};

} // namespace diffusion
