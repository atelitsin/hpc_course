add_executable(task3 main.cpp)
target_include_directories(task3 PRIVATE include)
target_link_libraries(task3 PRIVATE OpenMP::OpenMP_CXX)

add_executable(task3_bench bench_integral.cpp)
target_include_directories(task3_bench PRIVATE include)
target_link_libraries(task3_bench PRIVATE OpenMP::OpenMP_CXX)
