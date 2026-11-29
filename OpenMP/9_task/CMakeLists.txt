add_executable(task9 main.cpp)
target_include_directories(task9 PRIVATE ../4_task/include)
target_link_libraries(task9 PRIVATE OpenMP::OpenMP_CXX)
