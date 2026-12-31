// The four pieces of Intel's TBB that G5 uses, on one thread: no library to install, one core for each bot, the same result every time.
#pragma once
namespace tbb
{
    struct split {};
    struct auto_partitioner {};

    template <typename T> class blocked_range
    {
        T _begin, _end;
    public:
        blocked_range(T begin, T end) : _begin(begin), _end(end) {}
        T begin() const { return _begin; }
        T end() const { return _end; }
    };

    template <typename Range, typename Body> void parallel_for(const Range& range, const Body& body) { body(range); }
    template <typename Range, typename Body> void parallel_for(const Range& range, const Body& body, const auto_partitioner&) { body(range); }
    template <typename Range, typename Body> void parallel_reduce(const Range& range, Body& body) { body(range); }
}
