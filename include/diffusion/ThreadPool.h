#pragma once
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <queue>
#include <stop_token>
#include <thread>
#include <vector>

namespace diffusion
{

/// 고정 크기 스레드 풀
///
/// 스레드를 생성 시점에 한 번만 만들어 두고, 작업만 반복해서 전달한다.
/// 매 시간 단계마다 스레드를 생성·종료하는 비용을 없애기 위해 사용한다.
class ThreadPool
{
public:
    /// threadCount개의 작업 스레드를 생성한다. 0이면 1개로 취급한다.
    explicit ThreadPool(unsigned threadCount);

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    /// 종료 처리는 std::jthread가 담당한다 (소멸 시 stop 요청 후 join).
    ~ThreadPool() = default;

    unsigned Size() const { return static_cast<unsigned>(workers.size()); }

    /// func(0) … func(taskCount − 1)을 풀의 스레드들이 나눠 실행하고,
    /// 모두 끝날 때까지 기다린 뒤 반환한다.
    void ParallelFor(std::size_t taskCount, const std::function<void(std::size_t)>& func);

private:
    /// 작업 스레드의 메인 루프: 작업이 들어올 때까지 대기 → 실행 → 반복
    void WorkerLoop(std::stop_token stopToken);

    std::mutex mutex;                            // tasks, pending 보호
    std::condition_variable_any workAvailable;   // 작업 도착 알림 (stop_token으로 깨울 수 있음)
    std::condition_variable allDone;             // 남은 작업 0 알림
    std::queue<std::function<void()>> tasks;
    std::size_t pending = 0;                     // 아직 완료되지 않은 작업 수

    // 멤버는 선언의 역순으로 소멸하므로 workers를 마지막에 선언한다.
    // 스레드가 모두 join된 뒤에 그 스레드들이 사용하던 mutex와 condition variable이 소멸해야 한다.
    std::vector<std::jthread> workers;
};

} // namespace diffusion
