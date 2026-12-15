#pragma once
#include <cstddef>
#include <vector>

// 2D 격자 상태 + FTCS 한 단계
// 데이터는 1차원 vector에 row-major로 저장 (y * width + x)
class Diffusion2D
{
public:
    // [6일차] 가로·세로가 3 미만이면 std::invalid_argument 예외
    explicit Diffusion2D(std::size_t gridWidth, std::size_t gridHeight);

    // 위쪽 경계(y=0)에서 [xBegin, xEnd) 구간을 value로 고정 (마스크 창)
    void SetTopWindow(std::size_t xBegin, std::size_t xEnd, double value);

    // 한 시간 단계 (2D 안정 조건: r ≤ 0.25)
    // y 바깥 / x 안쪽 → 메모리를 순서대로 읽는다 (캐시 친화)
    void Step(double r);

    // [4일차 실험용] 결과는 Step과 완전히 같고, 루프 순서만 x 바깥 / y 안쪽
    // → 안쪽 루프가 한 번 돌 때마다 메모리를 width칸씩 건너뛴다 (캐시 비친화)
    void StepColumnMajor(double r);

    // [5일차] 내부 행을 threadCount개 구간으로 나눠 동시에 계산
    // threadCount가 0이면 1로 취급
    void StepParallel(double r, unsigned threadCount);

    double At(std::size_t x, std::size_t y) const { return current[Index(x, y)]; }
    std::size_t Width() const { return width; }
    std::size_t Height() const { return height; }

    // [4일차] 결과 비교용 (벤치마크·테스트에서 세 방식의 결과가 같은지 확인)
    const std::vector<double>& Data() const { return current; }

private:
    std::size_t Index(std::size_t x, std::size_t y) const { return y * width + x; }

    // [5일차] 행 [yBegin, yEnd)만 계산 (swap 없음)
    // Step과 StepParallel이 같은 계산 코드를 공유하기 위한 도우미
    void StepRows(double r, std::size_t yBegin, std::size_t yEnd);

    std::size_t width;
    std::size_t height;
    std::vector<double> current;
    std::vector<double> next;
};
