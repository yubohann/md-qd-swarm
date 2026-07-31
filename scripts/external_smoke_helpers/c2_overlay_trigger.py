#!/usr/bin/env python3
"""Publish the upstream C2 exploration trigger, without selecting a route."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2


def _write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wait-seconds", type=float, default=0.0)
    parser.add_argument("--subscriber-profile", choices=("none", "odom_cloud"), default="none")
    parser.add_argument("--post-publish-observe-seconds", type=float, default=0.0)
    parser.add_argument("--completion-output", type=Path)
    args = parser.parse_args()
    if (
        not math.isfinite(args.wait_seconds)
        or args.wait_seconds < 0.0
        or not math.isfinite(args.post_publish_observe_seconds)
        or args.post_publish_observe_seconds < 0.0
    ):
        raise ValueError(
            "wait and post-publish observation durations must be finite and non-negative"
        )

    started_at_unix_seconds = time.time()
    rospy.init_node("c2_overlay_native_trigger", anonymous=True, disable_signals=True)
    publisher = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1, latch=True)
    subscriber_message_counts = Counter()
    subscriptions = []

    def record_message(_message, topic):
        subscriber_message_counts.update((topic,))

    if args.subscriber_profile == "odom_cloud":
        for agent_id in (1, 2):
            subscriptions.extend(
                (
                    rospy.Subscriber(
                        f"/lidar_slam/odom_{agent_id}",
                        Odometry,
                        record_message,
                        callback_args=f"odom_{agent_id}",
                        queue_size=20,
                    ),
                    rospy.Subscriber(
                        f"/quad_{agent_id}/pcl_render_node/cloud",
                        PointCloud2,
                        record_message,
                        callback_args=f"cloud_{agent_id}",
                        queue_size=2,
                    ),
                )
            )
    if args.wait_seconds:
        rospy.sleep(args.wait_seconds)
    rospy.sleep(0.5)
    message = PoseStamped()
    message.header.stamp = rospy.Time.now()
    message.header.frame_id = "world"
    message.pose.position.z = 1.0
    message.pose.orientation.w = 1.0
    publisher.publish(message)
    published_at_unix_seconds = time.time()

    def payload(status):
        return {
            "schema_version": "c2-overlay-native-trigger-v2",
            "case_id": args.case_id,
            "started_at_unix_seconds": started_at_unix_seconds,
            "wait_seconds": args.wait_seconds,
            "published_at_unix_seconds": published_at_unix_seconds,
            "subscriber_profile": args.subscriber_profile,
            "subscriber_message_counts": dict(sorted(subscriber_message_counts.items())),
            "post_publish_observe_seconds": args.post_publish_observe_seconds,
            "published_topics": ["/move_base_simple/goal"],
            "status": status,
            "claim_limit": (
                "This is C2's public start trigger with an optional passive observer profile. "
                "It carries no candidate, target, trajectory geometry, QD, RL or RFG decision."
            ),
        }

    # The publication record is intentionally separate from completion. The
    # runner can now measure the actual public trigger while this process stays
    # alive as the passive observer control.
    _write_json_atomic(args.output, payload("PUBLISHED"))
    if args.post_publish_observe_seconds:
        rospy.sleep(args.post_publish_observe_seconds)
    else:
        rospy.sleep(0.5)
    completed_payload = payload("PASS")
    _write_json_atomic(args.completion_output or args.output, completed_payload)
    print(json.dumps(completed_payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
