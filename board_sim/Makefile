CXX = g++

TARGET = landing_assessment
BUILD_DIR = build

HAILO_INC = /home/root/objectTrackerV4/hailort/hailort/libhailort/include
HAILO_LIB = /usr/lib
# Generated MAVLink 2 C headers (header-only), copied from
# sample_code/visual_based_navigation/third_party/mavlink/c_library_v2
MAVLINK_INC = third_party/mavlink/c_library_v2

CXXFLAGS = -std=c++17 -O2 -Wall -Wextra \
           -Iinclude \
           -I$(HAILO_INC) \
           -I$(MAVLINK_INC) \
           $(shell pkg-config --cflags opencv4)

LDFLAGS = $(shell pkg-config --libs opencv4) \
          -L$(HAILO_LIB) \
          -Wl,-rpath,$(HAILO_LIB) \
          -lhailort -lpthread

SRC = src/main.cpp \
      src/scene_seg.cpp \
      src/landing_types.cpp \
      src/landing_detector.cpp \
      src/landing_zone_fusion.cpp \
      src/landing_zone_assessment.cpp \
      src/landing_zone_tracker.cpp \
      src/landing_telemetry.cpp \
      src/landing_overlay.cpp \
      src/mavlink/MavlinkManager.cpp
OBJ = $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(SRC))
HDR = $(wildcard include/*.hpp include/mavlink/*.hpp)

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(OBJ) -o $@ $(LDFLAGS)

# generated MAVLink headers trigger this warning on every packed struct
$(BUILD_DIR)/mavlink/MavlinkManager.o: CXXFLAGS += -Wno-address-of-packed-member

$(BUILD_DIR)/%.o: src/%.cpp $(HDR)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# ---- test runs ------------------------------------------------------------
SEG_HEF = yolov26_scene_seg_hailo8_fixed.hef
DET_HEF = /home/root/yolov11_drone_land_hailo8.hef
GCS_IP ?= 192.168.1.76

# synthetic helipad approach + descent (ground truth in data/landing_sim.avi.truth.csv)
landing-sim: $(TARGET)
	./$(TARGET) --hef $(SEG_HEF) --det-hef $(DET_HEF) --video data/landing_sim.avi \
	    --truth data/landing_sim.avi.truth.csv --out output/landing_sim \
	    --mavlink --mavlink-ip $(GCS_IP)

# navigation simulation flight (no helipad, 60 m)
sim-flight: $(TARGET)
	./$(TARGET) --hef $(SEG_HEF) --det-hef $(DET_HEF) --video sim_flight.avi --alt 60 \
	    --out output/sim_flight --mavlink --mavlink-ip $(GCS_IP)

# Gazebo simulation: RTP/H.264 from the PC on UDP 5600, overlay back to the PC
# on UDP 5601, MAVLink to/from the PC (it sends altitude/yaw, we send LANDING_TARGET)
# (60 deg = the Gazebo down camera; the detector is marginal on the sim pad texture: 0.2)
SIM_HFOV ?= 60
SIM_DET_THRESH ?= 0.2
SIM_VIDEO_PORT ?= 5600
sim-gazebo: $(TARGET)
	./$(TARGET) --hef $(SEG_HEF) --det-hef $(DET_HEF) --stream $(SIM_VIDEO_PORT) --view-out $(GCS_IP):5601 \
	    --hfov $(SIM_HFOV) --det-thresh $(SIM_DET_THRESH) --merge-pad-parts --headless --out output/sim_gazebo --mavlink --mavlink-ip $(GCS_IP)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

.PHONY: all clean landing-sim sim-flight sim-gazebo
