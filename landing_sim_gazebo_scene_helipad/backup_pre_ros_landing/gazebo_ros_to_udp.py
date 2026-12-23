
#!/usr/bin/env python3

import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst


class GazeboVideoSender(Node):

    def __init__(self):
        super().__init__("gazebo_video_udp_sender")

        self.width = 640
        self.height = 480
        self.fps = 15
        self.destination_ip = "192.168.1.2"
        self.destination_port = 5600

        self.bridge = CvBridge()
        self.frame_count = 0
        self.last_report = time.monotonic()
        self.last_error = None

        Gst.init(None)

        pipeline_description = (
            "appsrc name=source "
            "is-live=true block=false format=time do-timestamp=true "
            "caps=video/x-raw,format=I420,"
            "width=640,height=480,framerate=15/1 "
            "! queue max-size-buffers=1 leaky=downstream "
            "! x264enc tune=zerolatency "
            "speed-preset=ultrafast bitrate=1000 key-int-max=15 "
            "byte-stream=true "
            "! video/x-h264,profile=baseline "
            "! h264parse "
            "! rtph264pay config-interval=1 pt=96 "
            "! udpsink host=192.168.1.2 port=5600 "
            "sync=false async=false"
        )

        self.pipeline = Gst.parse_launch(pipeline_description)
        self.appsrc = self.pipeline.get_by_name("source")

        result = self.pipeline.set_state(Gst.State.PLAYING)

        if result == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Could not start GStreamer pipeline")

        self.subscription = self.create_subscription(
            Image,
            "/drone/down_camera/image",
            self.image_callback,
            1
        )

        self.stats_timer = self.create_timer(5.0, self.report_stats)

        self.get_logger().info(
            f"Streaming Gazebo camera to "
            f"{self.destination_ip}:{self.destination_port}"
        )

    def image_callback(self, msg):

        try:
            # Convert ROS image to RGB
            rgb = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="rgb8"
            )

            if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
                self.get_logger().warning(
                    f"Unexpected image size: {rgb.shape[1]}x{rgb.shape[0]}"
                )
                return

            # Convert RGB to I420 (YUV 4:2:0)
            i420 = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420)

            frame_data = np.ascontiguousarray(i420).tobytes()

            # Allocate and populate GStreamer buffer
            buffer = Gst.Buffer.new_allocate(None, len(frame_data), None)
            buffer.fill(0, frame_data)

            # Timestamp when buffer enters appsrc
            flow = self.appsrc.emit("push-buffer", buffer)

            if flow != Gst.FlowReturn.OK:
                self.get_logger().warning(
                    f"GStreamer push-buffer returned: {flow}"
                )
                return

            self.frame_count += 1

            # Check asynchronous GStreamer errors
            bus = self.pipeline.get_bus()
            message = bus.pop_filtered(Gst.MessageType.ERROR)

            if message:
                error, debug = message.parse_error()
                self.get_logger().error(
                    f"GStreamer error: {error}; {debug}"
                )

        except Exception as error:
            self.get_logger().error(f"Frame processing error: {error}")

    def report_stats(self):

        now = time.monotonic()
        elapsed = now - self.last_report

        fps = self.frame_count / elapsed if elapsed > 0 else 0.0

        self.get_logger().info(
            f"Frames sent: {self.frame_count}, "
            f"average send rate: {fps:.2f} FPS"
        )

        self.frame_count = 0
        self.last_report = now

    def destroy_node(self):

        self.get_logger().info("Stopping video pipeline")

        self.pipeline.set_state(Gst.State.NULL)

        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = GazeboVideoSender()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
