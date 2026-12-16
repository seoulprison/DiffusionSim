// 마스크 창을 통한 2D 확산의 실시간 히트맵 (SFML)
//
// 조작키
//   Space    일시정지 / 재개
//   Up/Down  프레임당 계산 단계 ×2 / ÷2
//   M        마스크 경계 전환 (Absorbing ↔ Reflecting)
//   C        색 전환 (흑백 ↔ 컬러맵)
//   R        초기화
//
// 렌더링: 농도를 RGBA 픽셀 버퍼에 쓰고 텍스처 한 장으로 업로드해 draw 호출 1번으로 그린다.
//        (칸마다 도형을 그리면 200×200 격자에서 프레임당 draw 호출이 4만 번이 된다)
// 갱신 주기: 화면 갱신(60fps)과 시뮬레이션 진행(프레임당 단계 수)을 분리한다.
// 상태 표시: 폰트 파일 의존성을 두지 않기 위해 창 제목을 사용한다.

#include "diffusion/Diffusion2D.h"
#include "diffusion/ThreadPool.h"

#include <SFML/Graphics.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

// 라이브러리 이름(diffusion::)을 이 실행 파일 안에서만 생략한다. 헤더에는 쓰지 않는다.
using namespace diffusion;

namespace
{
    // 격자·화면
    constexpr std::size_t GridWidth  = 200;
    constexpr std::size_t GridHeight = 200;
    constexpr unsigned    CellPixels = 3;      // 칸 1개 = 3×3 픽셀 → 600×600 창

    // 시뮬레이션
    constexpr double R = 0.2;                  // 2D 안정 조건 r ≤ 0.25

    constexpr int MinStepsPerFrame = 1;
    constexpr int MaxStepsPerFrame = 1024;
    constexpr int DefaultStepsPerFrame = 64;

    constexpr std::size_t MaskBegin = 80;      // 마스크 창 [80, 120)
    constexpr std::size_t MaskEnd   = 120;

    // 색 변환
    struct Rgb
    {
        sf::Uint8 r, g, b;
    };

    // inferno 계열 컬러맵의 기준 색 (검정 → 보라 → 빨강 → 주황 → 연노랑)
    // 흑백보다 낮은 농도 영역의 차이가 잘 보인다.
    constexpr std::array<Rgb, 5> ColorStops{{
        {  0,   0,   4},
        { 87,  16, 110},
        {188,  55,  84},
        {249, 142,   9},
        {252, 255, 164},
    }};

    /// 0~1 값을 인접한 두 기준 색 사이에서 선형 보간
    Rgb Colormap(double v)
    {
        const double scaled = v * static_cast<double>(ColorStops.size() - 1);
        const std::size_t i = std::min(static_cast<std::size_t>(scaled), ColorStops.size() - 2);
        const double t = scaled - static_cast<double>(i);

        auto lerp = [t](sf::Uint8 a, sf::Uint8 b)
        {
            return static_cast<sf::Uint8>(static_cast<double>(a) + (static_cast<double>(b) - static_cast<double>(a)) * t);
        };

        return {lerp(ColorStops[i].r, ColorStops[i + 1].r),
                lerp(ColorStops[i].g, ColorStops[i + 1].g),
                lerp(ColorStops[i].b, ColorStops[i + 1].b)};
    }

    Rgb Grayscale(double v)
    {
        const auto g = static_cast<sf::Uint8>(v * 255.0);
        return {g, g, g};
    }

    /// 농도 → RGBA 픽셀 버퍼 (픽셀 인덱스는 격자와 같은 행 우선 순서 × 4바이트)
    /// 수치 오차로 1을 살짝 넘는 값이 8비트로 변환될 때 감기지 않도록 [0, 1]로 자른다.
    void FillPixels(const Diffusion2D& sim, std::vector<sf::Uint8>& pixels, bool useColormap)
    {
        for (std::size_t y = 0; y < sim.Height(); ++y)
        {
            for (std::size_t x = 0; x < sim.Width(); ++x)
            {
                const double c = std::clamp(sim.At(x, y), 0.0, 1.0);
                const Rgb color = useColormap ? Colormap(c) : Grayscale(c);

                const std::size_t i = (y * sim.Width() + x) * 4;
                pixels[i + 0] = color.r;
                pixels[i + 1] = color.g;
                pixels[i + 2] = color.b;
                pixels[i + 3] = 255;
            }
        }
    }

    Diffusion2D MakeSimulation(MaskBoundary mode)
    {
        Diffusion2D sim(GridWidth, GridHeight);
        sim.SetTopWindow(MaskBegin, MaskEnd, 1.0);
        sim.SetMaskBoundary(mode);
        return sim;
    }

    /// 화면·조작 상태
    struct ViewState
    {
        bool paused = false;
        bool useColormap = true;
        int stepsPerFrame = DefaultStepsPerFrame;
        long long totalSteps = 0;
        MaskBoundary mask = MaskBoundary::Reflecting;
    };

    std::string MakeTitle(const ViewState& s)
    {
        std::string title = "DiffusionViz | step " + std::to_string(s.totalSteps)
                          + " | " + std::to_string(s.stepsPerFrame) + " steps/frame"
                          + " | mask: " + (s.mask == MaskBoundary::Reflecting ? "reflecting" : "absorbing")
                          + (s.paused ? " | PAUSED" : "")
                          + " | [Space][Up/Down][M][C][R]";
        return title;
    }

    /// 키 입력을 상태에 반영한다.
    /// @return 시뮬레이션을 초기화해야 하면 true
    bool HandleKey(sf::Keyboard::Key key, ViewState& s)
    {
        switch (key)
        {
        case sf::Keyboard::Space:
            s.paused = !s.paused;
            return false;
        case sf::Keyboard::Up:
            s.stepsPerFrame = std::min(s.stepsPerFrame * 2, MaxStepsPerFrame);
            return false;
        case sf::Keyboard::Down:
            s.stepsPerFrame = std::max(s.stepsPerFrame / 2, MinStepsPerFrame);
            return false;
        case sf::Keyboard::C:
            s.useColormap = !s.useColormap;
            return false;
        case sf::Keyboard::M:
            s.mask = (s.mask == MaskBoundary::Reflecting) ? MaskBoundary::Absorbing : MaskBoundary::Reflecting;
            return true;   // 두 경계 조건을 같은 초기 상태에서 비교할 수 있도록 초기화
        case sf::Keyboard::R:
            return true;
        default:
            return false;
        }
    }
}

int main()
{
    ViewState state;
    Diffusion2D sim = MakeSimulation(state.mask);

    // 스레드는 시작 시 한 번만 생성하고 매 단계 재사용한다.
    ThreadPool pool(std::max(1u, std::thread::hardware_concurrency()));

    const auto winW = static_cast<unsigned>(GridWidth) * CellPixels;
    const auto winH = static_cast<unsigned>(GridHeight) * CellPixels;
    sf::RenderWindow window(sf::VideoMode(winW, winH), MakeTitle(state));
    window.setFramerateLimit(60);

    std::vector<sf::Uint8> pixels(GridWidth * GridHeight * 4);

    sf::Texture texture;
    if (!texture.create(static_cast<unsigned>(GridWidth), static_cast<unsigned>(GridHeight)))
    {
        return 1;
    }

    sf::Sprite sprite(texture);
    sprite.setScale(static_cast<float>(CellPixels), static_cast<float>(CellPixels));

    int frame = 0;
    while (window.isOpen())
    {
        // 입력
        sf::Event event;
        while (window.pollEvent(event))
        {
            if (event.type == sf::Event::Closed)
            {
                window.close();
            }
            else if (event.type == sf::Event::KeyPressed)
            {
                if (HandleKey(event.key.code, state))
                {
                    sim = MakeSimulation(state.mask);
                    state.totalSteps = 0;
                }
                window.setTitle(MakeTitle(state));
            }
        }

        // 계산
        if (!state.paused)
        {
            for (int i = 0; i < state.stepsPerFrame; ++i)
            {
                sim.StepParallel(R, pool);
            }
            state.totalSteps += state.stepsPerFrame;
        }

        // 농도 → 픽셀 → GPU 업로드
        FillPixels(sim, pixels, state.useColormap);
        texture.update(pixels.data());

        // 그리기
        window.clear();
        window.draw(sprite);
        window.display();

        // 상태 표시는 약 0.25초(15프레임)마다 갱신한다.
        if (++frame % 15 == 0)
        {
            window.setTitle(MakeTitle(state));
        }
    }

    return 0;
}
