#include "c2_native_sdf_los_recorder.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <exception>
#include <iostream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace c2_expl {
namespace {

constexpr char kSchema[] = "c2-native-sdf-los-evidence-v1";
constexpr char kGeometrySource[] = "c2-native-live-sdf-map";
constexpr char kTimeSemantics[] = "same_cloud_callback_as_source_observation";

bool finiteVector(const Eigen::Vector3d& value) {
  return value.allFinite();
}

}  // namespace

NativeSdfLosRecorder::~NativeSdfLosRecorder() { close(); }

bool NativeSdfLosRecorder::validIdentifier(const std::string& value) {
  if (value.empty() || value.size() > 160) return false;
  for (const unsigned char ch : value) {
    if (!(std::isalnum(ch) || ch == '-' || ch == '_')) return false;
  }
  return true;
}

bool NativeSdfLosRecorder::validSha256(const std::string& value) {
  if (value.size() != 64) return false;
  for (const unsigned char ch : value) {
    if (!(std::isdigit(ch) || (ch >= 'a' && ch <= 'f'))) return false;
  }
  return true;
}

bool NativeSdfLosRecorder::parseFinite(const std::string& value, double& output) {
  try {
    size_t consumed = 0;
    output = std::stod(value, &consumed);
    return consumed == value.size() && std::isfinite(output);
  } catch (const std::exception&) {
    return false;
  }
}

std::string NativeSdfLosRecorder::jsonEscape(const std::string& value) {
  std::ostringstream out;
  for (const unsigned char ch : value) {
    if (ch == '\\' || ch == '"') out << '\\';
    out << ch;
  }
  return out.str();
}

std::string NativeSdfLosRecorder::sourceKey(
    const sensor_msgs::PointCloud2& message, int agent_id) {
  std::ostringstream out;
  out << "c2-cloud-a" << agent_id << '-' << message.header.stamp.sec << '-'
      << message.header.stamp.nsec << '-' << message.header.seq;
  return out.str();
}

bool NativeSdfLosRecorder::loadTargets(const std::string& path) {
  std::ifstream input(path);
  if (!input.is_open()) {
    addInputError("PRIVATE_TARGET_MANIFEST_UNREADABLE");
    return false;
  }
  std::string line;
  size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (line.empty() || line[0] == '#') continue;
    std::stringstream row(line);
    std::string id, x, y, z;
    std::string trailing;
    if (!std::getline(row, id, ',') || !std::getline(row, x, ',') ||
        !std::getline(row, y, ',') || !std::getline(row, z, ',') ||
        std::getline(row, trailing, ',')) {
      std::ostringstream reason;
      reason << "PRIVATE_TARGET_ROW_INVALID_" << line_number;
      addInputError(reason.str());
      continue;
    }
    double px = 0.0, py = 0.0, pz = 0.0;
    if (!validIdentifier(id) || !parseFinite(x, px) || !parseFinite(y, py) || !parseFinite(z, pz)) {
      std::ostringstream reason;
      reason << "PRIVATE_TARGET_VALUE_INVALID_" << line_number;
      addInputError(reason.str());
      continue;
    }
    targets_.push_back(Target{id, Eigen::Vector3d(px, py, pz)});
  }
  std::sort(targets_.begin(), targets_.end(), [](const Target& left, const Target& right) {
    return left.id < right.id;
  });
  for (size_t index = 1; index < targets_.size(); ++index) {
    if (targets_[index - 1].id == targets_[index].id) addInputError("PRIVATE_TARGET_ID_DUPLICATE");
  }
  if (targets_.empty()) addInputError("PRIVATE_TARGET_MANIFEST_EMPTY");
  if (!input.eof()) addInputError("PRIVATE_TARGET_MANIFEST_READ_FAILED");
  return input.good() || input.eof();
}

bool NativeSdfLosRecorder::initialize(const std::string& scene_id,
    const std::string& manifest_hash, const std::string& private_target_csv,
    const std::string& private_output_json, int agent_id) {
  close();
  enabled_ = false;
  closed_ = false;
  first_resolution_ = 0.0;
  targets_.clear();
  verdicts_.clear();
  input_errors_.clear();
  scene_id_ = scene_id;
  manifest_hash_ = manifest_hash;
  output_json_ = private_output_json;
  agent_id_ = agent_id;
  if (!validIdentifier(scene_id_) || !validSha256(manifest_hash_) ||
      private_target_csv.empty() || output_json_.empty() || agent_id_ < 1) {
    addInputError("NATIVE_SDF_RECORDER_CONFIGURATION_INVALID");
    return false;
  }
  loadTargets(private_target_csv);
  enabled_ = true;
  return input_errors_.empty();
}

std::string NativeSdfLosRecorder::queryLos(const Eigen::Vector3d& sensor,
    const Eigen::Vector3d& target, const SDFMap& native_map, double& resolution) {
  if (!finiteVector(sensor) || !finiteVector(target) || !native_map.isInMap(sensor) ||
      !native_map.isInMap(target)) return "OUT_OF_MAP";
  resolution = native_map.getResolution();
  if (!std::isfinite(resolution) || resolution <= 0.0) return "MAP_UNAVAILABLE";
  Eigen::Vector3d origin, size;
  native_map.getRegion(origin, size);
  RayCaster caster;
  caster.setParams(resolution, origin);
  // RayCaster returns false when both endpoints share one voxel.  There is
  // then no traversal evidence, so it must not become a synthetic CLEAR.
  if (!caster.input(sensor, target)) return "MAP_UNAVAILABLE";
  Eigen::Vector3i index;
  while (caster.nextId(index)) {
    const int inflated_occupancy = native_map.getInflateOccupancy(index);
    const int raw_occupancy = native_map.getOccupancy(index);
    // Match C2 FrontierFinder visibility: inflated obstacles and unknown
    // voxels block the ray.  Out-of-map indices are a recorder failure.
    if (inflated_occupancy < 0 || raw_occupancy < 0) return "MAP_UNAVAILABLE";
    if (inflated_occupancy == 1) return "OCCUPIED";
    if (raw_occupancy == SDFMap::UNKNOWN) return "UNKNOWN";
  }
  return "CLEAR";
}

void NativeSdfLosRecorder::recordUnavailablePose(const std::string& source_key) {
  addInputError("SENSOR_POSE_HEADER_MISSING");
  for (const Target& target : targets_) {
    verdicts_.push_back(Verdict{target.id, source_key, "MAP_UNAVAILABLE"});
  }
}

void NativeSdfLosRecorder::recordUpdatedCloud(const sensor_msgs::PointCloud2& message,
    const Eigen::Vector3d* synchronized_sensor_position, const SDFMap& native_map) {
  if (!enabled_ || closed_) return;
  const std::string key = sourceKey(message, agent_id_);
  if (std::any_of(verdicts_.begin(), verdicts_.end(), [&](const Verdict& row) {
        return row.source_key == key;
      })) {
    addInputError("DUPLICATE_NATIVE_SDF_SOURCE_KEY");
    return;
  }
  if (synchronized_sensor_position == nullptr) {
    recordUnavailablePose(key);
    return;
  }
  if (!finiteVector(*synchronized_sensor_position)) {
    addInputError("SYNCHRONIZED_SENSOR_POSE_NONFINITE");
    for (const Target& target : targets_) {
      verdicts_.push_back(Verdict{target.id, key, "MAP_UNAVAILABLE"});
    }
    return;
  }
  double resolution = 0.0;
  for (const Target& target : targets_) {
    verdicts_.push_back(Verdict{target.id, key,
        queryLos(*synchronized_sensor_position, target.position, native_map, resolution)});
  }
  if (first_resolution_ == 0.0 && resolution > 0.0) first_resolution_ = resolution;
  if (resolution <= 0.0 || (first_resolution_ > 0.0 &&
      std::abs(resolution - first_resolution_) > 1e-12)) {
    addInputError("NATIVE_SDF_RESOLUTION_CHANGED");
  }
}

void NativeSdfLosRecorder::recordUnavailableCloud(
    const sensor_msgs::PointCloud2& message, const std::string& input_error) {
  if (!enabled_ || closed_) return;
  const std::string key = sourceKey(message, agent_id_);
  if (std::any_of(verdicts_.begin(), verdicts_.end(), [&](const Verdict& row) {
        return row.source_key == key;
      })) {
    addInputError("DUPLICATE_NATIVE_SDF_SOURCE_KEY");
    return;
  }
  addInputError(input_error);
  for (const Target& target : targets_) {
    verdicts_.push_back(Verdict{target.id, key, "MAP_UNAVAILABLE"});
  }
}

void NativeSdfLosRecorder::addInputError(const std::string& value) {
  if (std::find(input_errors_.begin(), input_errors_.end(), value) == input_errors_.end()) {
    input_errors_.push_back(value);
  }
}

bool NativeSdfLosRecorder::writeJson() {
  if (output_json_.empty()) return false;
  std::ofstream output(output_json_, std::ios::trunc);
  if (!output.is_open()) return false;
  output << "{\n  \"schema_version\":\"" << kSchema << "\",\n"
         << "  \"benchmark_id\":\"C2-Explorer-MARSIM\",\n"
         << "  \"scene_id\":\"" << jsonEscape(scene_id_) << "\",\n"
         << "  \"evaluator_manifest_hash\":\"" << jsonEscape(manifest_hash_) << "\",\n"
         << "  \"native_geometry_source\":\"" << kGeometrySource << "\",\n"
         << "  \"native_map_resolution_m\":" << std::setprecision(17) << first_resolution_ << ",\n"
         << "  \"query_timestamp_semantics\":\"" << kTimeSemantics << "\",\n  \"verdicts\":[";
  for (size_t index = 0; index < verdicts_.size(); ++index) {
    if (index != 0) output << ',';
    const Verdict& row = verdicts_[index];
    output << "{\"target_id\":\"" << jsonEscape(row.target_id)
           << "\",\"source_observation_key\":\"" << jsonEscape(row.source_key)
           << "\",\"status\":\"" << row.status << "\"}";
  }
  output << "],\n  \"input_errors\":[";
  for (size_t index = 0; index < input_errors_.size(); ++index) {
    if (index != 0) output << ',';
    output << "\"" << jsonEscape(input_errors_[index]) << "\"";
  }
  output << "]\n}\n";
  output.flush();
  return output.good();
}

void NativeSdfLosRecorder::close() {
  if (closed_) return;
  closed_ = true;
  if (enabled_ && !writeJson()) {
    // No private ledger means the Python audit cannot obtain full coverage;
    // stderr makes the source-side failure visible without leaking private data.
    std::cerr << "[NativeSdfLosRecorder] PRIVATE_LEDGER_OUTPUT_UNWRITABLE\n";
  }
}

}  // namespace c2_expl
