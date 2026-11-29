add_executable(task8 main.cpp sections.cpp)
target_link_libraries(task8 PRIVATE OpenMP::OpenMP_CXX)

add_executable(task8_profile main.cpp sections.cpp)
target_compile_definitions(task8_profile PRIVATE TASK8_PROFILE)
target_link_libraries(task8_profile PRIVATE OpenMP::OpenMP_CXX)
