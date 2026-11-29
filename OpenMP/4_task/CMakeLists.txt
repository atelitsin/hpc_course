add_executable(task4 main.cpp)
target_include_directories(task4 PRIVATE include)
target_link_libraries(task4 PRIVATE OpenMP::OpenMP_CXX)

add_executable(task4_bench bench_matrix.cpp)
target_include_directories(task4_bench PRIVATE include)
target_link_libraries(task4_bench PRIVATE OpenMP::OpenMP_CXX)
