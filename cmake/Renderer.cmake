include("${CMAKE_CURRENT_LIST_DIR}/Korean.cmake" OPTIONAL)
if(PROJECT_NAME STREQUAL "d2k" AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  function(d2k_ko_renderer)
    set(ko "${CMAKE_SOURCE_DIR}/../work/renderer")
    target_include_directories(d2k_frontend BEFORE PUBLIC "${ko}")
    target_include_directories(d2k_frontend PRIVATE "${CMAKE_SOURCE_DIR}/src/render3d")
    get_target_property(front d2k_frontend SOURCES)
    list(FILTER front EXCLUDE REGEX "(platform/(menu|session)|render3d/(shader_blobs|terrain_v2|models|camera3d|renderer3d|gpu|shroud_haze3d|ssao|ground_clutter)|render/(art_pack|soft_shroud|command_panel))[.]cpp$")
    set_property(TARGET d2k_frontend PROPERTY SOURCES ${front}
      "${ko}/ko_blobs.cpp" "${ko}/terrain_v2.cpp" "${ko}/menu.cpp" "${ko}/session.cpp"
      "${ko}/camera3d.cpp" "${ko}/command_panel.cpp" "${ko}/shroud_haze3d.cpp" "${ko}/ssao.cpp"
      "${ko}/models.cpp" "${ko}/renderer3d.cpp" "${ko}/gpu.cpp" "${ko}/soft_shroud.cpp"
      "${ko}/ground_clutter.cpp" "${ko}/ko_art_pack.cpp")
    set_property(SOURCE "${ko}/ko_blobs.cpp" APPEND PROPERTY OBJECT_DEPENDS "${ko}/ko_shaders.inc")
  endfunction()
  cmake_language(DEFER CALL d2k_ko_renderer)
endif()
