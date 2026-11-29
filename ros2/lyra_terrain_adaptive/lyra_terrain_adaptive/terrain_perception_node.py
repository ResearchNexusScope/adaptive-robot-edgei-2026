"""Frozen DINOv2-small terrain classifier -> probabilities (ROS 2 Jazzy).

Publishes:
  /terrain/probabilities  std_msgs/Float32MultiArray  (order = labels.json)
  /terrain/label          std_msgs/String
  /terrain/perception_stale std_msgs/Bool

No claim of terrain-specific pretraining. Inference 2-5 Hz recommended;
navigation controller stays at its own rate. Stale -> governor uses unknown.
"""

from __future__ import annotations

from PIL import Image

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image as RosImage
    from std_msgs.msg import Bool, Float32MultiArray, String
except Exception:  # pragma: no cover
    rclpy = None  # type: ignore
    Node = object  # type: ignore

from adaptive_robot.deploy.terrain_vision import TerrainClassifier


class TerrainPerceptionNode(Node):  # type: ignore[misc]
    def __init__(self) -> None:
        if rclpy is None:  # pragma: no cover
            raise RuntimeError("rclpy not available; run inside ROS 2 Jazzy")
        super().__init__("terrain_perception")
        self.declare_parameter("model_path", "")
        self.declare_parameter("camera_topic", "/camera/image_raw")
        self.declare_parameter("rate_hz", 3.0)
        self.declare_parameter("stale_after_s", 1.0)
        self.declare_parameter("roi_x", 0.0)
        self.declare_parameter("roi_y", 0.45)
        self.declare_parameter("roi_w", 1.0)
        self.declare_parameter("roi_h", 0.45)

        model_path = str(self.get_parameter("model_path").value)
        if not model_path:
            raise ValueError("model_path must point to trained terrain artifacts dir")
        self.classifier = TerrainClassifier(model_path)
        self.labels = list(self.classifier.labels)
        self.rate = max(0.1, float(self.get_parameter("rate_hz").value))
        self.stale_after = max(0.1, float(self.get_parameter("stale_after_s").value))
        self.roi = tuple(float(self.get_parameter(k).value)
                         for k in ("roi_x", "roi_y", "roi_w", "roi_h"))
        self._last_infer_ns = -10**18
        self._last_msg_ns = -10**18
        self._bridge = None

        self.create_subscription(RosImage, str(self.get_parameter("camera_topic").value), self.on_image, 5)
        self.prob_pub = self.create_publisher(Float32MultiArray, "/terrain/probabilities", 5)
        self.label_pub = self.create_publisher(String, "/terrain/label", 5)
        self.stale_pub = self.create_publisher(Bool, "/terrain/perception_stale", 5)
        self.create_timer(1.0 / self.rate, self.publish_stale)
        self.get_logger().info(
            f"terrain_perception labels={self.labels} model={self.classifier.model_id} "
            "frozen backbone; not real-robot validated"
        )

    def _crop(self, img):
        x, y, w, h = self.roi
        W, H = img.size
        x0, y0 = int(x * W), int(y * H)
        x1, y1 = min(W, x0 + max(1, int(w * W))), min(H, y0 + max(1, int(h * H)))
        return img.crop((x0, y0, x1, y1))

    def on_image(self, msg) -> None:
        now = self.get_clock().now().nanoseconds
        if (now - self._last_infer_ns) / 1e9 < 1.0 / self.rate:
            return
        self._last_infer_ns = now
        try:
            if self._bridge is None:
                from cv_bridge import CvBridge
                self._bridge = CvBridge()
            cv = self._bridge.imgmsg_to_cv2(msg, "rgb8")
            import numpy as np
            pil = Image.fromarray(np.asarray(cv, dtype=np.uint8))
            label, confidence, proba = self.classifier.top(self._crop(pil))
            values = [float(proba.get(name, 0.0)) for name in self.labels]
            pmsg = Float32MultiArray(); pmsg.data = values; pmsg.layout.dim = []
            self.prob_pub.publish(pmsg)
            self.label_pub.publish(String(data=f"{label}:{confidence:.3f}"))
            self._last_msg_ns = now
            self.stale_pub.publish(Bool(data=False))
        except Exception as exc:  # never crash the node on a bad frame
            self.get_logger().warning(f"terrain inference failed: {exc}")
            self.stale_pub.publish(Bool(data=True))

    def publish_stale(self) -> None:
        now = self.get_clock().now().nanoseconds
        stale = (now - self._last_msg_ns) / 1e9 > self.stale_after
        self.stale_pub.publish(Bool(data=bool(stale)))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TerrainPerceptionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
