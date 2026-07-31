#ifndef C2_NATIVE_SDF_LOS_RECORDER_H_
#define C2_NATIVE_SDF_LOS_RECORDER_H_

#include <Eigen/Eigen>
#include <plan_env/raycast.h>
#include <plan_env/sdf_map.h>
#include <sensor_msgs/PointCloud2.h>

#include <fstream>
#include <string>
#include <vector>

namespace c2_expl {

class NativeSdfLosRecorder {
public:
  NativeSdfLosRecorder() = default;
  ~NativeSdfLosRecorder();

  bool initialize(const std::string& scene_id, const std::string& manifest_hash,
      const std::string& private_target_csv, const std::string& private_output_json,
      int agent_id);
  void recordUpdatedCloud(const sensor_msgs::PointCloud2& message,
      const Eigen::Vector3d* synchronized_sensor_position, const SDFMap& native_map);
  void recordUnavailableCloud(
      const sensor_msgs::PointCloud2& message, const std::string& input_error);
  void close();
  bool enabled() const { return enabled_; }

private:
  struct Target {
    std::string id;
    Eigen::Vector3d position;
  };
  struct Verdict {
    std::string target_id;
    std::string source_key;
    std::string status;
  };

  static bool validIdentifier(const std::string& value);
  static bool validSha256(const std::string& value);
  static std::string sourceKey(const sensor_msgs::PointCloud2& message, int agent_id);
  static std::string jsonEscape(const std::string& value);
  static bool parseFinite(const std::string& value, double& output);
  bool loadTargets(const std::string& path);
  std::string queryLos(const Eigen::Vector3d& sensor, const Eigen::Vector3d& target,
      const SDFMap& native_map, double& resolution);
  void recordUnavailablePose(const std::string& source_key);
  void addInputError(const std::string& value);
  bool writeJson();

  bool enabled_ = false;
  bool closed_ = false;
  std::string scene_id_;
  std::string manifest_hash_;
  std::string output_json_;
  int agent_id_ = 0;
  double first_resolution_ = 0.0;
  std::vector<Target> targets_;
  std::vector<Verdict> verdicts_;
  std::vector<std::string> input_errors_;
};

}  // namespace c2_expl

#endif  // C2_NATIVE_SDF_LOS_RECORDER_H_
