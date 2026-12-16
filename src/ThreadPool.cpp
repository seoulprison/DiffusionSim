#include "diffusion/ThreadPool.h"

#include <algorithm>
#include <utility>

namespace diffusion
{

ThreadPool::ThreadPool(unsigned threadCount)
{
    const unsigned count = std::max(1u, threadCount);
    workers.reserve(count);

    for (unsigned i = 0; i < count; ++i)
    {
        // jthread는 호출 대상의 첫 인자로 stop_token을 전달해 준다.
        workers.emplace_back([this](std::stop_token stopToken) { WorkerLoop(stopToken); });
    }
}

void ThreadPool::WorkerLoop(std::stop_token stopToken)
{
    while (true)
    {
        std::function<void()> task;

        {
            std::unique_lock lock(mutex);

            // 작업이 들어오거나 종료가 요청될 때까지 대기한다 (busy-wait 없음).
            // false = 종료 요청을 받았고 남은 작업도 없음
            if (!workAvailable.wait(lock, stopToken, [this] { return !tasks.empty(); }))
            {
                return;
            }

            task = std::move(tasks.front());
            tasks.pop();
        }

        // 작업 실행 중에는 lock을 잡지 않아야 다른 스레드도 동시에 작업을 꺼낼 수 있다.
        task();

        {
            std::lock_guard lock(mutex);
            if (--pending == 0)
            {
                allDone.notify_all();
            }
        }
    }
}

void ThreadPool::ParallelFor(std::size_t taskCount, const std::function<void(std::size_t)>& func)
{
    if (taskCount == 0)
    {
        return;
    }

    {
        std::lock_guard lock(mutex);
        pending += taskCount;
        for (std::size_t i = 0; i < taskCount; ++i)
        {
            // 이 함수는 모든 작업이 끝날 때까지 반환하지 않으므로 func를 참조로 캡처해도 안전하다.
            tasks.emplace([&func, i] { func(i); });
        }
    }
    workAvailable.notify_all();

    std::unique_lock lock(mutex);
    allDone.wait(lock, [this] { return pending == 0; });
}

} // namespace diffusion
