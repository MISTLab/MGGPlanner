#include "mgg_ros/planner_node.h"
#include "mgg_core/trail_route.h"
#include "mgg_core/local_planner.h"
#include <nlohmann/json.hpp>
#include <set>
#include <algorithm>
#include <deque>
#include <limits>
#include <iterator>

namespace mgg_ros {
namespace {
using Json = nlohmann::json;
constexpr std::size_t kBatch = 16;
std::uint64_t unsignedValue(const Json& value) {
  if (!value.is_number_unsigned() &&
      (!value.is_number_integer() || value.get<std::int64_t>() < 0))
    throw std::invalid_argument("unsigned integer");
  return value.get<std::uint64_t>();
}
Json cellJson(const mgg::CoverageCellId& id) {
  return {{"x",id.x},{"y",id.y},{"z",id.z},
      {"layer",id.layer == mgg::CoverageLayer::kGround ? "ground" : "aerial"}};
}
mgg::CoverageCellId cellFrom(const Json& value) {
  const auto layer = value.at("layer").get<std::string>();
  if (layer != "ground" && layer != "aerial") throw std::invalid_argument("cell layer");
  for (const auto* coordinate : {"x","y","z"}) {
    const auto& number=value.at(coordinate);
    if (!number.is_number_integer() || (number.is_number_unsigned() &&
        number.get<std::uint64_t>()>static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())))
      throw std::invalid_argument("cell coordinate");
  }
  mgg::CoverageCellId id{value.at("x").get<std::int64_t>(),value.at("y").get<std::int64_t>(),
      value.at("z").get<std::int64_t>(),layer == "ground" ? mgg::CoverageLayer::kGround : mgg::CoverageLayer::kAerial};
  if (id.layer == mgg::CoverageLayer::kGround && id.z != 0) throw std::invalid_argument("ground z");
  return id;
}
Json evidenceJson(const mgg::CoverageRevision& r) {
  return {{"map_epoch",r.map_epoch},{"map_revision",r.map_revision},
      {"solution_order",{r.solution_revision,r.solution_optimizer}},{"solution_origin",r.solution_origin}};
}
mgg::CoverageRevision evidenceFrom(const Json& value, const std::string& frame) {
  const auto optimizer=unsignedValue(value.at("solution_order").at(1));
  const auto origin=unsignedValue(value.at("solution_origin"));
  if (optimizer>UINT32_MAX || origin>UINT32_MAX || value.at("solution_order").size()!=2)
    throw std::invalid_argument("solution identity");
  return {frame,unsignedValue(value.at("map_epoch")),
      unsignedValue(value.at("solution_order").at(0)),unsignedValue(value.at("map_revision")),
      static_cast<std::uint32_t>(optimizer),static_cast<std::uint32_t>(origin)};
}
bool sameEvidence(const mgg::CoverageRevision& a, const mgg::CoverageRevision& b) {
  return a.deployment_frame == b.deployment_frame && a.map_epoch == b.map_epoch &&
      a.map_revision == b.map_revision && mgg::sameCoverageSolution(a,b);
}
Json authorityJson(const mgg::MolaSnapshotRequest& authority) {
  return {{"component_id",authority.component_id},{"geometry_revision",authority.geometry_revision},
      {"evidence",evidenceJson(*authority.coverage_revision)}};
}
}

struct CoverageAttemptState {
  struct Offer { mgg::CoverageCellId cell; mgg::CoverageRevision evidence; Json wire; };
  // received_s: when its latest snapshot last arrived, by this robot's clock.
  // accepted_s: when this snapshot first arrived (received_s also moves when it is sent again).
  struct Peer { std::uint64_t boot=0, sequence=0; std::set<std::uint64_t> retired; Json snapshot; double received_s=0, accepted_s=0; };
  struct Result { mgg::CoverageCellId cell; mgg::CoverageRevision evidence; Json wire; };
  struct DroneAdmission {
    std::string session, request;
    std::uint64_t goal=0, cancellation=0, request_generation=0, exploration_generation=0;
    mgg::CoverageCellId cell;
    mgg::CoverageRevision evidence;
    mgg::MolaSnapshotRequest authority;
    std::string offer;
    enum class Advisory { kCurrent, kPending, kSuperseded };
    Advisory advisory=Advisory::kCurrent;
  };
  std::deque<DroneAdmission> drone_admissions;
  std::map<mgg::CoverageCellId,Offer> offers;
  std::map<int,Peer> peers;
  std::map<std::string,Result> results;
  std::map<std::uint64_t,std::uint64_t> seen_attempts;
  std::uint64_t local_epoch=0;
  std::set<std::uint64_t> retired_local_epochs;
  std::optional<std::pair<int,std::string>> selected_offer;
  std::uint64_t next_offer=0, sequence=0;
  std::string last_payload, last_operator_payload;
  std::uint64_t operator_sequence=0;
};

void PlannerNode::setupCoverageAttempts() {
  if (coverage_attempts_) return;
  coverage_attempts_ = std::make_shared<CoverageAttemptState>();
  coverage_attempts_pub_ = create_publisher<std_msgs::msg::String>(
      "coverage_attempts",rclcpp::QoS(1).reliable().transient_local());
  coverage_failures_pub_ = create_publisher<std_msgs::msg::String>(
      "coverage_failures",rclcpp::QoS(1).reliable().transient_local());
  rclcpp::SubscriptionOptions options; options.callback_group=callback_group_;
  coverage_peer_state_sub_ = create_subscription<std_msgs::msg::String>("coverage_peer_state",
      rclcpp::QoS(10).reliable(),[this](std_msgs::msg::String::ConstSharedPtr message){onCoveragePeerState(message);},options);
  coverage_drone_attempt_sub_=create_subscription<std_msgs::msg::String>("coverage_drone_attempt",
      rclcpp::QoS(10).reliable(),[this](std_msgs::msg::String::ConstSharedPtr message){onCoverageDroneAttempt(message);},options);
  coverage_attempts_timer_ = create_timer(std::chrono::seconds(1),[this]{
      const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
      refreshCoverage();
      auto& admissions=coverage_attempts_->drone_admissions;
      if (!admissions.empty() && admissions.back().advisory==CoverageAttemptState::DroneAdmission::Advisory::kPending) {
        // Retry one authenticated advisory fact after ordinary map refresh.
        // Clear first: every identity/correction rejection permanently drops it;
        // only a still-compatible pending load may defer it again.
        auto& admission=admissions.back();
        admission.advisory=CoverageAttemptState::DroneAdmission::Advisory::kCurrent;
        auto message=std::make_shared<std_msgs::msg::String>();
        message->data=Json{{"session_id",admission.session},{"request_id",admission.request},
            {"goal_id",admission.goal},{"terminal",false},
            {"reason","adapter_preflight_wall_refusal"}}.dump();
        onCoverageDroneAttempt(message);
      }
      publishCoverageAttempts(); },callback_group_);
}

void PlannerNode::rememberCoverageDroneGoal(const mgg_msgs::srv::PlannerSrv::Request& request,
    const mgg_msgs::srv::PlannerSrv::Response& response) {
  if (!droneExplorationV2() || !coverage_attempts_ || request.session_id.empty() ||
      request.request_id.empty() || !response.goal_id || response.path.empty()) return;
  // A new published path supersedes old unflown proposals even if its own
  // immutable coverage admission cannot be captured during a successor load.
  for (auto& old:coverage_attempts_->drone_admissions)
    if (old.session!=request.session_id || old.request!=request.request_id || old.goal!=response.goal_id)
      old.advisory=CoverageAttemptState::DroneAdmission::Advisory::kSuperseded;
  if (!coverage_ || !coverage_target_cell_ || !mola_map_ ||
      mola_map_->coverageEvidence()!=coverage_evidence_) return;
  const auto authority=mola_map_->activeRequest();
  const auto* cell=coverage_->find(*coverage_target_cell_);
  if (!authority || !coverageRouteAuthorityMatches(*authority) || !cell || !cell->evidence ||
      !cell->work_complete) return;
  auto& admissions=coverage_attempts_->drone_admissions;
  const auto cancellation=cancellations_.load();
  admissions.erase(std::remove_if(admissions.begin(),admissions.end(),[&](const auto& old){
    return old.session!=request.session_id || old.cancellation!=cancellation ||
        (old.request==request.request_id && old.goal==response.goal_id);
  }),admissions.end());
  admissions.push_back({request.session_id,request.request_id,response.goal_id,cancellation,
      request_generation_.load(),exploration_generation_.load(),
      *coverage_target_cell_,*cell->evidence,*authority,currentCoverageOfferId(*coverage_target_cell_)});
  while (admissions.size()>16) admissions.pop_front();
}

void PlannerNode::onCoverageDroneAttempt(std_msgs::msg::String::ConstSharedPtr message) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if (!droneExplorationV2() || !coverage_attempts_ || !coverage_drone_active_ || message->data.size()>4096) return;
  try {
    const auto result=Json::parse(message->data);
    const bool terminal=result.at("terminal").get<bool>();
    if (terminal) {
      if (result.at("reason")!="ego_initial_geometric_exhaustion" ||
          !unsignedValue(result.at("ego_command_sequence")) ||
          unsignedValue(result.at("ego_command_sequence"))!=unsignedValue(result.at("ego_goal_sequence"))) return;
    } else if (result.at("reason")!="adapter_preflight_wall_refusal") return;
    const auto session=result.at("session_id").get<std::string>();
    const auto request=result.at("request_id").get<std::string>();
    const auto goal=unsignedValue(result.at("goal_id"));
    if (session!=coverage_drone_session_) return;
    // Cancel may arrive on the independent input executor, even while no
    // planning callback runs. Its generation, not the interruption counter,
    // fences a delayed result after the same session is reactivated.
    const std::lock_guard<std::mutex> cancellation_fence(cancellation_mutex_);
    auto& admissions=coverage_attempts_->drone_admissions;
    const auto found=std::find_if(admissions.begin(),admissions.end(),[&](const auto& item){
      return item.session==session && item.request==request && item.goal==goal &&
          item.cancellation==cancellations_.load() &&
          item.request_generation==request_generation_.load() &&
          item.exploration_generation==exploration_generation_.load();
    });
    if (found==admissions.end()) return;
    const auto admission=*found;
    bool recorded=false;
    if (terminal) {
      recorded=recordCoverageAttempt(admission.cell,admission.authority,admission.evidence,true,
          "ego_initial_geometric_exhaustion",unsignedValue(result.at("planner_epoch")),
          unsignedValue(result.at("attempt_sequence")),admission.offer);
    } else {
      // An adapter refusal is not a completed EGO planning attempt. Keep its
      // cooldown out of EGO's epoch/sequence retirement state, and never let
      // a replaced, unflown proposal block newer work.
      if (found->advisory==CoverageAttemptState::DroneAdmission::Advisory::kSuperseded) return;
      found->advisory=CoverageAttemptState::DroneAdmission::Advisory::kSuperseded;
      if (std::next(found)!=admissions.end() || !coverage_ || !mola_map_ ||
          !coverage_target_cell_ || !(*coverage_target_cell_==admission.cell) ||
          !coverageRouteAuthorityMatches(admission.authority) ||
          robot_params_.coverage_type<0 || robot_params_.coverage_type>3) return;
      const auto* current=coverage_->find(admission.cell);
      if (!current || current->retired || !current->evidence || !current->work_complete ||
          !sameEvidence(*current->evidence,admission.evidence) ||
          (!admission.offer.empty() && currentCoverageOfferId(admission.cell)!=admission.offer)) return;
      if (!coverage_ready_ || mola_map_->coverageEvidence()!=coverage_evidence_) {
        found->advisory=CoverageAttemptState::DroneAdmission::Advisory::kPending;
        return;
      }
      // An unrelated compatible global update does not erase an unchanged
      // cell's short operational cooldown. Exact current evidence is required;
      // this never certifies a path, persistent wall, or terminal failure.
      const mgg::CoverageAttempt attempt{static_cast<int>(planning_params_.robot_id),
          "adapter_preflight_wall_refusal",0,0,admission.offer,admission.evidence};
      recorded=coverage_->reportFailure(admission.cell,admission.evidence,robot_params_.coverage_type,
          false,now().seconds(),tour_params_.route_retry_s,attempt);
      if (recorded) publishCoverageAttempts();
    }
    if (!recorded) return;
    admissions.erase(found);
    if (coverage_target_cell_ && *coverage_target_cell_==admission.cell) {
      tour_planner_->releaseTarget();
      coverage_target_cell_.reset();
      coverage_target_position_.reset();
    }
  } catch (const std::exception&) { return; }
}

std::string PlannerNode::currentCoverageOfferId(const mgg::CoverageCellId& cell) const {
  if (!coverage_attempts_ || !coverage_attempts_->selected_offer) return {};
  const auto& [source,id]=*coverage_attempts_->selected_offer;
  const auto peer=coverage_attempts_->peers.find(source);
  if (peer == coverage_attempts_->peers.end()) return {};
  for (const auto& offer:peer->second.snapshot.value("offers",Json::array()))
    if (offer.at("offer_id")==id && cellFrom(offer.at("cell"))==cell) return id;
  return {};
}

std::optional<mgg::CoverageCellId> PlannerNode::offeredCoverageCell() {
  if (!coverage_attempts_ || !coverage_ || !coverage_ready_ || !mola_map_ ||
      mola_map_->coverageEvidence()!=coverage_evidence_ || robot_params_.coverage_type<0 ||
      robot_params_.coverage_type>3) return std::nullopt;
  // Never rebind an in-flight target to a newly arriving offer. Its original
  // token is part of the immutable guidance/attempt identity.
  if (coverage_target_cell_) {
    if (!currentCoverageOfferId(*coverage_target_cell_).empty()) return coverage_target_cell_;
    return std::nullopt;
  }
  const auto bit=std::uint32_t{1} << robot_params_.coverage_type;
  for (const auto& [source,peer]:coverage_attempts_->peers) {
    if (peer.snapshot.value("deployment_frame",std::string{}) != coverage_->revision().deployment_frame) continue;
    for (const auto& offer:peer.snapshot.value("offers",Json::array())) {
      const auto id=offer.at("offer_id").get<std::string>();
      if (!(offer.at("eligible_types").get<std::uint32_t>() & bit) ||
          coverage_attempts_->results.count(id)) continue;
      const auto cell=cellFrom(offer.at("cell"));
      const auto* own=coverage_->find(cell);
      if (!own || own->retired || !own->work_complete || !own->has_frontiers ||
          !(own->eligible_types & bit) || !coverage_->retryAvailable(cell,robot_params_.coverage_type,now().seconds())) continue;
      // Offered work uses our own current observations, never the peer's map.
      if (own->owner!=static_cast<int>(planning_params_.robot_id))
        coverage_->setClaim(cell,planning_params_.robot_id,own->claim_version+1);
      coverage_attempts_->selected_offer={{source,id}};
      return cell;
    }
  }
  coverage_attempts_->selected_offer.reset();
  return std::nullopt;
}

bool PlannerNode::recordCoverageAttempt(const mgg::CoverageCellId& cell,
    const mgg::MolaSnapshotRequest& authority, const mgg::CoverageRevision& evidence,
    bool terminal, const std::string& reason, std::uint64_t epoch, std::uint64_t sequence,
    const std::string& offer_id) {
  if (!coverage_attempts_ || !coverage_ || !coverage_ready_ || !mola_map_ ||
      mola_map_->coverageEvidence()!=coverage_evidence_ || !coverageRouteAuthorityMatches(authority) ||
      !epoch || !sequence || reason.empty() || reason.size()>128 ||
      robot_params_.coverage_type<0 || robot_params_.coverage_type>3) return false;
  const auto active=mola_map_->activeRequest();
  if (!active || active->geometry_revision!=authority.geometry_revision) return false;
  const auto* current=coverage_->find(cell);
  if (!current || !current->evidence || !current->work_complete ||
      !sameEvidence(*current->evidence,evidence)) return false;
  auto& state=*coverage_attempts_;
  if (state.retired_local_epochs.count(epoch)) return false;
  if (!state.seen_attempts.count(epoch) && state.seen_attempts.size()>=64) return false;
  if (state.seen_attempts[epoch]>=sequence) return false;
  int offer_owner=-1;
  if (!offer_id.empty()) {
    for (const auto& [source,peer]:state.peers)
      for (const auto& offer:peer.snapshot.value("offers",Json::array()))
        if (offer.at("offer_id")==offer_id && cellFrom(offer.at("cell"))==cell &&
            (offer.at("eligible_types").get<std::uint32_t>() & (std::uint32_t{1}<<robot_params_.coverage_type)))
          offer_owner=source;
    if (offer_owner<0 || (!state.results.count(offer_id) && state.results.size()>=kBatch)) return false;
  }
  mgg::CoverageAttempt attempt{static_cast<int>(planning_params_.robot_id),reason,epoch,sequence,offer_id,evidence};
  if (!coverage_->reportFailure(cell,evidence,robot_params_.coverage_type,terminal,
      now().seconds(),tour_params_.route_retry_s,attempt)) return false;
  if (state.local_epoch && state.local_epoch!=epoch) state.retired_local_epochs.insert(state.local_epoch);
  state.local_epoch=epoch;
  state.seen_attempts[epoch]=sequence;
  if (terminal && offer_owner>=0) {
    Json result=authorityJson(authority);
    result["evidence"]=evidenceJson(evidence);
    result.update({{"offer_id",offer_id},{"source_robot",offer_owner},{"cell",cellJson(cell)},
        {"terminal",true},{"reason",reason},{"planner_epoch",epoch},{"attempt_sequence",sequence}});
    state.results[offer_id]={cell,evidence,result};
  }
  publishCoverageAttempts();
  return true;
}

namespace {
constexpr std::size_t kTrailPoints = 600;
// A well-formed [x, y] of a peer's snapshot.
std::optional<Eigen::Vector2d> pointFrom(const Json& value) {
  if (!value.is_array() || value.size() != 2 || !value[0].is_number() || !value[1].is_number() ||
      !std::isfinite(value[0].get<double>()) || !std::isfinite(value[1].get<double>()))
    return std::nullopt;
  return Eigen::Vector2d(value[0].get<double>(), value[1].get<double>());
}
}

std::optional<Eigen::Vector2d> PlannerNode::coveragePosition() const {
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  if (!active) return std::nullopt;
  return (active->deployment_from_component * active->component_from_navigation *
      current_state_.head<3>()).head<2>().eval();
}

void PlannerNode::noteCoveragePathEnd(const Eigen::Vector3d& navigation_point) {
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  if (!active || !navigation_point.allFinite()) return;
  coverage_path_end_ = {(active->deployment_from_component * active->component_from_navigation *
      navigation_point).head<2>().eval(), now().seconds()};
}

std::optional<Eigen::Vector2d> PlannerNode::coverageHeading() const {
  if (objectiveRouteIsGuidance() && coverage_target_position_)
    return coverage_target_position_->head<2>().eval();
  if (coverage_path_end_ && std::abs(now().seconds() - coverage_path_end_->second) <= kPeerIntentS)
    return coverage_path_end_->first;
  // A robot going nowhere is heading for where it stands.
  return coveragePosition();
}

std::vector<PlannerNode::PeerIntent> PlannerNode::peerIntents() const {
  std::vector<PeerIntent> intents;
  if (!coverage_attempts_ || !coverage_) return intents;
  const double now_s = now().seconds();
  for (const auto& [source, peer] : coverage_attempts_->peers) {
    if (peer.snapshot.value("deployment_frame", std::string{}) !=
            coverage_->revision().deployment_frame ||
        std::abs(now_s - peer.received_s) > kPeerIntentS) continue;
    const auto at = peer.snapshot.find("position");
    const auto position = at == peer.snapshot.end() ? std::nullopt : pointFrom(*at);
    if (!position) continue;
    // A peer that sends no heading is heading for where it is.
    const auto heading = peer.snapshot.find("heading");
    const auto to = heading == peer.snapshot.end() ? std::nullopt : pointFrom(*heading);
    intents.push_back({source, peer.snapshot.value("robot_type", 0) != 3, *position,
                       to.value_or(*position)});
  }
  return intents;
}

std::vector<mgg::Trail> PlannerNode::groundTrails() const {
  constexpr double kUnknown = std::numeric_limits<double>::quiet_NaN();
  std::vector<mgg::Trail> trails(1);
  const bool own_heights = coverage_visited_z_.size() == coverage_visited_.size();
  for (std::size_t i = 0; i < coverage_visited_.size(); ++i)
    trails.front().emplace_back(coverage_visited_[i].x(), coverage_visited_[i].y(),
                                own_heights ? coverage_visited_z_[i] : kUnknown);
  if (!coverage_attempts_ || !coverage_) return trails;
  for (const auto& [source, peer] : coverage_attempts_->peers) {
    if (peer.snapshot.value("deployment_frame", std::string{}) !=
        coverage_->revision().deployment_frame) continue;
    // A drone's trail (robot type 3) is not ground a robot can drive.
    if (peer.snapshot.value("robot_type", 0u) == 3u) continue;
    const auto trail = peer.snapshot.find("trail");
    if (trail == peer.snapshot.end() || !trail->is_array() || trail->size() > kTrailPoints) continue;
    const auto heights = peer.snapshot.find("trail_z");
    const bool known = heights != peer.snapshot.end() && heights->is_array() &&
        heights->size() == trail->size();
    trails.emplace_back();
    for (std::size_t i = 0; i < trail->size(); ++i) {
      const auto point = pointFrom((*trail)[i]);
      if (point)
        trails.back().emplace_back(point->x(), point->y(),
            known && (*heights)[i].is_number() ? (*heights)[i].get<double>() : kUnknown);
    }
  }
  return trails;
}

std::vector<mgg::Trail> PlannerNode::dronePeerTrails() const {
  std::vector<mgg::Trail> trails;
  if (!coverage_attempts_ || !coverage_) return trails;
  const double ground_lift =
      aerial_home_height_m_ > 0.0 ? aerial_home_height_m_ : 1.0;
  for (const auto& [source, peer] : coverage_attempts_->peers) {
    if (peer.snapshot.value("deployment_frame", std::string{}) !=
        coverage_->revision().deployment_frame) continue;
    const bool peer_aerial = peer.snapshot.value("robot_type", 0u) == 3u;
    const auto trail = peer.snapshot.find("trail");
    if (trail == peer.snapshot.end() || !trail->is_array() ||
        trail->size() > kTrailPoints) continue;
    const auto heights = peer.snapshot.find("trail_z");
    if (heights == peer.snapshot.end() || !heights->is_array() ||
        heights->size() != trail->size()) continue;
    mgg::Trail out;
    out.reserve(trail->size());
    const double lift = peer_aerial ? 0.0 : ground_lift;
    for (std::size_t i = 0; i < trail->size(); ++i) {
      const auto point = pointFrom((*trail)[i]);
      if (!point || !(*heights)[i].is_number()) continue;
      const double z = (*heights)[i].get<double>();
      if (!std::isfinite(z)) continue;
      out.emplace_back(point->x(), point->y(), z + lift);
    }
    if (!out.empty()) trails.push_back(std::move(out));
  }
  return trails;
}

PlannerNode::FleetRoutes PlannerNode::fleetRoutes(const Eigen::Vector3d& here) const {
  FleetRoutes fleet{mgg::TrailGraph(groundTrails(), kVisitedStepM), here, {}, {}};
  fleet.own = fleet.graph.lengthsFrom(here, kTrailReachM);
  for (const auto& peer : peerIntents()) {
    if (!peer.ground) continue;
    // A peer's height is not sent: it is on every level.
    const Eigen::Vector3d at(peer.at.x(), peer.at.y(), std::numeric_limits<double>::quiet_NaN());
    fleet.others.emplace_back(peer.at, fleet.graph.lengthsFrom(at, kTrailReachM));
  }
  return fleet;
}

std::pair<double, double> PlannerNode::routesTo(const FleetRoutes& fleet,
                                                const Eigen::Vector3d& at) const {
  const auto route = [&](const std::vector<double>& lengths, const Eigen::Vector2d& from) {
    const double over = fleet.graph.lengthTo(lengths, at, kFrontierReachM);
    return std::isfinite(over) ? over : (at.head<2>() - from).norm();
  };
  double theirs = std::numeric_limits<double>::infinity();
  for (const auto& [position, lengths] : fleet.others)
    theirs = std::min(theirs, route(lengths, position));
  return {route(fleet.own, fleet.here.head<2>()), theirs};
}

std::vector<Eigen::Vector3d> PlannerNode::peerPoints3D(bool driven) const {
  std::vector<Eigen::Vector3d> points;
  if (!coverage_attempts_ || !coverage_) return points;
  constexpr double kUnknown = std::numeric_limits<double>::quiet_NaN();
  for (const auto& [source, peer] : coverage_attempts_->peers) {
    if (peer.snapshot.value("deployment_frame", std::string{}) !=
            coverage_->revision().deployment_frame ||
        (peer.snapshot.value("robot_type", 0) != 3) != driven) continue;
    const auto trail = peer.snapshot.find("trail");
    if (trail == peer.snapshot.end() || !trail->is_array() || trail->size() > kTrailPoints) continue;
    const auto heights = peer.snapshot.find("trail_z");
    const bool known = heights != peer.snapshot.end() && heights->is_array() &&
        heights->size() == trail->size();
    for (std::size_t i = 0; i < trail->size(); ++i) {
      const auto point = pointFrom((*trail)[i]);
      if (point)
        points.emplace_back(point->x(), point->y(),
            known && (*heights)[i].is_number() ? (*heights)[i].get<double>() : kUnknown);
    }
  }
  return points;
}

std::vector<Eigen::Vector2d> PlannerNode::peerPoints(bool driven) const {
  std::vector<Eigen::Vector2d> points;
  for (const auto& p : peerPoints3D(driven)) points.push_back(p.head<2>());
  return points;
}

double PlannerNode::bodyWidth() const {
  const Eigen::Vector3d body = robot_params_.physicalSize();
  return std::min(body.x(), body.y());
}

void PlannerNode::onBlockedSpots(geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  if (!active || msg->header.frame_id.empty()) return;
  Eigen::Isometry3d navigation_from_spots = Eigen::Isometry3d::Identity();
  if (msg->header.frame_id != world_frame_) {
    try {
      const auto transform = tf_buffer_->lookupTransform(world_frame_, msg->header.frame_id,
                                                         tf2::TimePointZero);
      const auto& t = transform.transform.translation;
      const auto& q = transform.transform.rotation;
      navigation_from_spots.linear() = Eigen::Quaterniond(q.w, q.x, q.y, q.z).toRotationMatrix();
      navigation_from_spots.translation() = Eigen::Vector3d(t.x, t.y, t.z);
      if (!navigation_from_spots.matrix().allFinite()) return;
    } catch (const tf2::TransformException&) { return; }
  }
  // A message replaces the set: position x, y where the robot was blocked
  // (its local planner's frame), z the seconds it still keeps away.
  const Eigen::Isometry3d deployment_from_spots = active->deployment_from_component *
      active->component_from_navigation * navigation_from_spots;
  const double now_s = now().seconds();
  coverage_blocked_.clear();
  for (const auto& pose : msg->poses) {
    const Eigen::Vector3d at(pose.position.x, pose.position.y, 0);
    if (!at.allFinite() || !std::isfinite(pose.position.z) || pose.position.z <= 0) continue;
    coverage_blocked_.push_back({(deployment_from_spots * at).head<2>().eval(),
                                 now_s + pose.position.z});
  }
}

std::vector<PlannerNode::BlockedSpot> PlannerNode::peerBlocked() const {
  std::vector<BlockedSpot> spots;
  if (!coverage_attempts_ || !coverage_) return spots;
  const double now_s = now().seconds();
  for (const auto& [source, peer] : coverage_attempts_->peers) {
    // Peer input: same deployment, a ground robot no wider than this one,
    // bounded, well-formed [x, y, seconds left] triples.
    if (peer.snapshot.value("deployment_frame", std::string{}) !=
            coverage_->revision().deployment_frame ||
        peer.snapshot.value("robot_type", 0) == 3) continue;
    const auto width = peer.snapshot.find("width");
    const auto sent = peer.snapshot.find("blocked");
    if (width == peer.snapshot.end() || !width->is_number() ||
        !(width->get<double>() <= bodyWidth() + 1e-6) ||
        sent == peer.snapshot.end() || !sent->is_array() || sent->size() > kBlockedSent) continue;
    for (const auto& value : *sent) {
      if (!value.is_array() || value.size() != 3 || !value[0].is_number() ||
          !value[1].is_number() || !value[2].is_number()) continue;
      const Eigen::Vector3d spot(value[0].get<double>(), value[1].get<double>(),
                                 value[2].get<double>());
      // Never longer than the sender's own rule keeps it: five minutes.
      const double until_s = peer.accepted_s + std::min(spot.z(), 300.0);
      if (spot.allFinite() && until_s > now_s) spots.push_back({spot.head<2>().eval(), until_s});
    }
  }
  return spots;
}

bool PlannerNode::inTroubleSpot(const Eigen::Vector3d& deployment_point) {
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  if (!active) return false;
  refreshNoGoZones();
  if (no_go_.inside(active->component_from_navigation.inverse() *
                    active->deployment_from_component.inverse() * deployment_point)) return true;
  const double now_s = now().seconds();
  const auto near = [&](const BlockedSpot& spot) {
    return spot.until_s > now_s &&
        (spot.at - deployment_point.head<2>()).norm() < robot_params_.turningRadius();
  };
  const auto shared = peerBlocked();
  return std::any_of(coverage_blocked_.begin(), coverage_blocked_.end(), near) ||
      std::any_of(shared.begin(), shared.end(), near);
}

void PlannerNode::publishSharedBlocked() {
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  if (!active || !shared_blocked_pub_) return;
  const Eigen::Isometry3d navigation_from_deployment =
      active->component_from_navigation.inverse() * active->deployment_from_component.inverse();
  geometry_msgs::msg::PoseArray message;
  message.header.frame_id = world_frame_;
  message.header.stamp = now();
  const double now_s = now().seconds();
  for (const auto& spot : peerBlocked()) {
    const Eigen::Vector3d placed = navigation_from_deployment *
        Eigen::Vector3d(spot.at.x(), spot.at.y(), 0);
    geometry_msgs::msg::Pose pose;
    pose.position.x = placed.x(); pose.position.y = placed.y();
    pose.position.z = spot.until_s - now_s;  // Seconds left.
    pose.orientation.w = 1;
    message.poses.push_back(pose);
  }
  shared_blocked_pub_->publish(message);
}

std::vector<Eigen::Vector3d> PlannerNode::peerSpent() const {
  std::vector<Eigen::Vector3d> spent;
  if (!coverage_attempts_ || !coverage_) return spent;
  constexpr double kUnknown = std::numeric_limits<double>::quiet_NaN();
  for (const auto& [source, peer] : coverage_attempts_->peers) {
    if (peer.snapshot.value("deployment_frame", std::string{}) !=
        coverage_->revision().deployment_frame) continue;
    const auto sent = peer.snapshot.find("spent");
    if (sent == peer.snapshot.end() || !sent->is_array() || sent->size() > kSpentSent) continue;
    for (const auto& value : *sent) {
      if (value.is_array() && value.size() == 3 &&
          value[0].is_number() && value[1].is_number() && value[2].is_number()) {
        const Eigen::Vector3d pt(value[0].get<double>(), value[1].get<double>(),
                                 value[2].get<double>());
        if (pt.allFinite()) spent.push_back(pt);
      } else if (const auto point = pointFrom(value)) {
        spent.emplace_back(point->x(), point->y(), kUnknown);
      }
    }
  }
  return spent;
}

std::vector<Eigen::Vector3d> PlannerNode::peerFrontiers() const {
  std::vector<Eigen::Vector3d> frontiers;
  if (!coverage_attempts_ || !coverage_) return frontiers;
  for (const auto& [source, peer] : coverage_attempts_->peers) {
    // Peer input: same deployment, ground robots only (drone frontiers have no
    // driven ground trail and caused ground robots to stall at rock walls).
    if (peer.snapshot.value("deployment_frame", std::string{}) !=
            coverage_->revision().deployment_frame ||
        peer.snapshot.value("robot_type", 0) == 3) continue;
    const auto sent = peer.snapshot.find("frontiers");
    if (sent == peer.snapshot.end() || !sent->is_array() || sent->size() > kFrontiersSent) continue;
    for (const auto& value : *sent) {
      if (!value.is_array() || value.size() != 3 || !value[0].is_number() ||
          !value[1].is_number() || !value[2].is_number()) continue;
      const Eigen::Vector3d point(value[0].get<double>(), value[1].get<double>(),
                                  value[2].get<double>());
      if (point.allFinite()) frontiers.push_back(point);
    }
  }
  return frontiers;
}

std::vector<Eigen::Vector3d> PlannerNode::sharedFrontiers() const {
  std::vector<Eigen::Vector3d> shared;
  const auto active = mola_map_ ? mola_map_->activeRequest() : std::nullopt;
  if (!active) return shared;
  const Eigen::Vector3d here = active->deployment_from_component *
      active->component_from_navigation * current_state_.head<3>();
  const auto peers = peerIntents();
  if (std::none_of(peers.begin(), peers.end(), [](const auto& peer) { return peer.ground; }))
    return shared;
  const auto fleet = fleetRoutes(here);
  const bool is_ground = objectiveRouteIsGuidance();
  std::vector<std::pair<double, Eigen::Vector3d>> left;
  for (const auto& frontier : openFrontiers(here)) {
    if (!frontier.band || frontier.trail_gap < kViewRangeM) continue;
    const auto [mine, theirs] = routesTo(fleet, frontier.surface);
    if (!is_ground || theirs < mine) left.emplace_back(theirs, frontier.surface);
  }
  // Those nearest to the robots that may take them first.
  std::stable_sort(left.begin(), left.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  if (left.size() > kFrontiersSent) left.resize(kFrontiersSent);
  for (const auto& way : left) shared.push_back(way.second);
  return shared;
}

std::vector<Eigen::Vector2d> PlannerNode::peerLive() const {
  std::vector<Eigen::Vector2d> points;
  for (const auto& peer : peerIntents()) {
    if (!peer.ground) continue;
    points.push_back(peer.at);
    // The line between too, a point every kVisitedStepM, so that no robot
    // slips in between: only to a heading point within the lidar's reach
    // over floor. To one farther the way is not the straight line.
    const Eigen::Vector2d to = peer.heading - peer.at;
    for (double along = kVisitedStepM; to.norm() <= kFrontierReachM && along < to.norm();
         along += kVisitedStepM)
      points.push_back(peer.at + to.normalized() * along);
    if (to.norm() > 0) points.push_back(peer.heading);
  }
  return points;
}

std::vector<geometry_msgs::msg::Point> PlannerNode::coverageVisited() const {
  std::vector<geometry_msgs::msg::Point> visited;
  if (!mola_map_ || !coverage_) return visited;
  const auto active = mola_map_->activeRequest();
  if (!active) return visited;
  const Eigen::Isometry3d navigation_from_deployment =
      active->component_from_navigation.inverse() * active->deployment_from_component.inverse();
  const double z = (active->deployment_from_component * active->component_from_navigation *
      current_state_.head<3>()).z();
  const auto add = [&](const std::vector<Eigen::Vector2d>& points) {
    for (const auto& at : points) {
      const Eigen::Vector3d placed = navigation_from_deployment * Eigen::Vector3d(at.x(), at.y(), z);
      geometry_msgs::msg::Point point;
      point.x = placed.x(); point.y = placed.y(); point.z = placed.z();
      visited.push_back(point);
    }
  };
  const auto add3d = [&](const std::vector<Eigen::Vector3d>& points) {
    for (const auto& at : points) {
      if (std::isfinite(at.z()) && std::abs(at.z() - z) >= 3.0) continue;
      const Eigen::Vector3d placed = navigation_from_deployment * Eigen::Vector3d(at.x(), at.y(), z);
      geometry_msgs::msg::Point point;
      point.x = placed.x(); point.y = placed.y(); point.z = placed.z();
      visited.push_back(point);
    }
  };
  // The other ground robots' trails on this level (within 3 m Z) and where
  // each is and is heading count as seen in the local planner's gain. Exclude
  // the drone's flown trail so fast aerial passes down shared trunks do not
  // blind ground local progression (global openFrontiers still prefers unflown
  // branches).
  add3d(peerPoints3D(true));
  add(peerLive());
  return visited;
}

void PlannerNode::noteCoverageVisited() {
  if (!mola_map_ || !coverage_ || !have_odometry_) return;
  const auto active = mola_map_->activeRequest();
  if (!active) return;
  const Eigen::Vector3d at = active->deployment_from_component *
      active->component_from_navigation * current_state_.head<3>();
  const bool moved_xy = coverage_visited_.empty() ||
      (coverage_visited_.back() - at.head<2>()).norm() > kVisitedStepM;
  const bool moved_z = !coverage_visited_z_.empty() &&
      std::isfinite(coverage_visited_z_.back()) && std::isfinite(at.z()) &&
      std::abs(coverage_visited_z_.back() - at.z()) > kVisitedStepM;
  if (moved_xy || moved_z) {
    // Points noted without a height (the trail was replaced) have none.
    coverage_visited_z_.resize(coverage_visited_.size(),
                               std::numeric_limits<double>::quiet_NaN());
    coverage_visited_.push_back(at.head<2>());
    coverage_visited_z_.push_back(at.z());
  }
}

bool PlannerNode::coverageTrailRoute(const Eigen::Vector3d& goal,
    std::vector<geometry_msgs::msg::Point>& route) const {
  route.clear();
  if (!mola_map_ || !coverage_) return false;
  const auto active = mola_map_->activeRequest();
  if (!active) return false;
  const Eigen::Isometry3d deployment_from_navigation =
      active->deployment_from_component * active->component_from_navigation;
  const Eigen::Isometry3d navigation_from_deployment = deployment_from_navigation.inverse();
  const Eigen::Vector3d robot = current_state_.head<3>();
  const double robot_height = (deployment_from_navigation * robot).z();
  // Every robot's trail in the navigation frame, where the no-go zones are.
  // A point without a height is placed at the robot's and keeps none.
  auto trails = groundTrails();
  for (auto& trail : trails)
    for (auto& point : trail) {
      const bool known = std::isfinite(point.z());
      point = navigation_from_deployment *
          Eigen::Vector3d(point.x(), point.y(), known ? point.z() : robot_height);
      if (!known) point.z() = std::numeric_limits<double>::quiet_NaN();
    }
  // No goal means home: where this robot's own trail begins.
  if (!goal.allFinite() && trails.front().empty()) return false;
  // Known gap: the goal joins the trail at the point nearest in a straight
  // line, so across a wall from the goal the last leg is the local
  // planner's alone (KNOWN_GAPS.md item 8).
  const Eigen::Vector3d end = goal.allFinite() ? goal : trails.front().front();
  // To a goal on its own trail (home) the robot goes back over its own
  // trail: ground it has driven needs no terrain proof (LocalPlanner::
  // certify), another robot's does, and a Scout Mini sent home over a
  // Bunker's trail stood in a passage it had never driven with every way
  // on refused (fleet6-integ3-r1, 2026-11-17). Over the other robots'
  // trails only when its own gives no route.
  const bool on_own_trail = std::any_of(trails.front().begin(), trails.front().end(),
      [&](const Eigen::Vector3d& point) {
        return (point.head<2>() - end.head<2>()).norm() <= 1.25 * kVisitedStepM &&
               !(std::abs(point.z() - end.z()) > mgg::kTrailLevelM);
      });
  auto points = on_own_trail
      ? mgg::trailRoute({trails.front()}, robot, end, no_go_, kVisitedStepM, kTrailReachM)
      : std::vector<Eigen::Vector3d>{};
  if (points.empty())
    points = mgg::trailRoute(trails, robot, end, no_go_, kVisitedStepM, kTrailReachM);
  if (points.empty()) return false;
  for (const auto& at : points) {
    geometry_msgs::msg::Point point;
    point.x = at.x(); point.y = at.y(); point.z = std::isfinite(at.z()) ? at.z() : robot.z();
    route.push_back(point);
  }
  if (goal.allFinite()) {
    geometry_msgs::msg::Point last;
    last.x = goal.x(); last.y = goal.y(); last.z = goal.z();
    route.push_back(last);
  }
  return true;
}

void PlannerNode::publishCoverageAttempts() {
  if (!coverage_attempts_ || !coverage_ || !coverage_ready_ || !mola_map_ ||
      mola_map_->coverageEvidence()!=coverage_evidence_ || robot_params_.coverage_type<0 ||
      robot_params_.coverage_type>3) return;
  const auto authority=mola_map_->activeRequest();
  if (!authority || !authority->coverage_revision || !coverageRouteAuthorityMatches(*authority)) return;
  auto& state=*coverage_attempts_;
  for(auto it=state.offers.begin();it!=state.offers.end();) {
    const auto* cell=coverage_->find(it->first);
    if(!cell || !cell->evidence || !sameEvidence(*cell->evidence,it->second.evidence) ||
        cell->retired || cell->state!=mgg::CoverageState::kBlocked) it=state.offers.erase(it);
    else ++it;
  }
  for(auto it=state.results.begin();it!=state.results.end();) {
    const auto* cell=coverage_->find(it->second.cell);
    bool offered=false;
    for(const auto& [_,peer]:state.peers) for(const auto& offer:peer.snapshot.value("offers",Json::array()))
      offered |= offer.at("offer_id")==it->first;
    if(!offered || !cell || !cell->evidence || !sameEvidence(*cell->evidence,it->second.evidence))
      it=state.results.erase(it);
    else {
      // Explicitly reaffirm unchanged cell evidence under our current
      // authority; no peer compares this revision to its own map.
      it->second.wire["component_id"]=authority->component_id;
      it->second.wire["geometry_revision"]=authority->geometry_revision;
      ++it;
    }
  }
  // A peer may offer the same cell after our own attempt already finished.
  // Rebind that existing, still-current own evidence to its token; do not
  // invent another search or require a robot to repeat an identical failure.
  for (const auto& [source,peer]:state.peers) {
    if (peer.snapshot.at("deployment_frame")!=coverage_->revision().deployment_frame) continue;
    for (const auto& offer:peer.snapshot.at("offers")) {
      const auto token=offer.at("offer_id").get<std::string>();
      if (state.results.count(token) || state.results.size()>=kBatch ||
          !(offer.at("eligible_types").get<std::uint32_t>() & (std::uint32_t{1}<<robot_params_.coverage_type))) continue;
      const auto id=cellFrom(offer.at("cell"));
      const auto* cell=coverage_->find(id);
      if (!cell || !cell->evidence || !cell->work_complete || cell->retired) continue;
      const auto& failure=cell->failures[robot_params_.coverage_type];
      const auto& attempt=failure.attempt;
      if (!failure.complete || attempt.source_robot!=static_cast<int>(planning_params_.robot_id) ||
          !attempt.source_evidence || !sameEvidence(*attempt.source_evidence,*cell->evidence) ||
          !attempt.planner_epoch || !attempt.attempt_sequence || attempt.reason.empty()) continue;
      Json result=authorityJson(*authority);
      result.update({{"offer_id",token},{"source_robot",source},{"cell",cellJson(id)},
          {"terminal",true},{"reason",attempt.reason},{"planner_epoch",attempt.planner_epoch},
          {"attempt_sequence",attempt.attempt_sequence},{"evidence",evidenceJson(*cell->evidence)}});
      state.results.emplace(token,CoverageAttemptState::Result{id,*cell->evidence,result});
    }
  }
  Json cells=Json::array();
  for(const auto& [id,cell]:coverage_->cells()) {
    if(cell.retired || !cell.evidence || (cell.state!=mgg::CoverageState::kBlocked &&
        cell.state!=mgg::CoverageState::kUnreachable)) continue;
    Json failures=Json::array(); std::uint32_t remaining=cell.eligible_types;
    for(unsigned type=0;type<cell.failures.size();++type) {
      const auto& failed=cell.failures[type]; if(!failed.blocked) continue;
      if(failed.complete) remaining &= ~(std::uint32_t{1}<<type);
      failures.push_back({{"robot_type",type},{"source_robot",failed.attempt.source_robot<0 ? static_cast<int>(planning_params_.robot_id) : failed.attempt.source_robot},
          {"reason",failed.attempt.reason.empty() ? "temporary_local_failure" : failed.attempt.reason},{"terminal",failed.complete},
          {"planner_epoch",failed.attempt.planner_epoch},{"attempt_sequence",failed.attempt.attempt_sequence}});
    }
    cells.push_back({{"cell",cellJson(id)},{"state",cell.state==mgg::CoverageState::kUnreachable ? "unreachable":"blocked"},
        {"eligible_types",cell.eligible_types},{"failures",failures}});
    if(cell.work_complete && cell.failures[robot_params_.coverage_type].complete && remaining &&
        !state.offers.count(id) && state.offers.size()<kBatch) {
      Json offer=authorityJson(*authority);
      const auto token=std::to_string(planning_params_.robot_id)+":"+
          std::to_string(planner_config_state_.incarnation)+":"+std::to_string(++state.next_offer);
      offer.update({{"offer_id",token},{"cell",cellJson(id)},{"eligible_types",remaining},
          {"evidence",evidenceJson(*cell.evidence)}});
      state.offers.emplace(id,CoverageAttemptState::Offer{id,*cell.evidence,offer});
    }
  }
  Json snapshot=authorityJson(*authority);
  snapshot["evidence"]=evidenceJson(coverage_->revision());
  snapshot.update({{"version",1},{"source_robot",planning_params_.robot_id},
      {"robot_type",robot_params_.coverage_type},{"boot",planner_config_state_.incarnation},
      {"deployment_frame",authority->coverage_revision->deployment_frame},
      {"offers",Json::array()},{"results",Json::array()},{"cells",cells}});
  for(const auto& [_,offer]:state.offers) snapshot["offers"].push_back(offer.wire);
  for(const auto& [_,result]:state.results) snapshot["results"].push_back(result.wire);
  auto operator_snapshot=snapshot;
  // For the other robots only: the most recent kTrailPoints of this robot's
  // trail, where it is and where it is heading. A drone's too: ground it
  // has flown over, or is flying to, is not another robot's to explore.
  const auto wire=[](const Eigen::Vector2d& point) {
    return Json::array({std::round(point.x()*10)/10,std::round(point.y()*10)/10});
  };
  snapshot["trail"]=Json::array();
  // The points' heights, in the same order (null: none).
  snapshot["trail_z"]=Json::array();
  const bool heights=coverage_visited_z_.size()==coverage_visited_.size();
  for(std::size_t i=coverage_visited_.size()>kTrailPoints ? coverage_visited_.size()-kTrailPoints : 0;
      i<coverage_visited_.size();++i) {
    snapshot["trail"].push_back(wire(coverage_visited_[i]));
    snapshot["trail_z"].push_back(heights && std::isfinite(coverage_visited_z_[i])
        ? Json(std::round(coverage_visited_z_[i]*10)/10) : Json());
  }
  if(const auto at=coveragePosition()) snapshot["position"]=wire(*at);
  if(const auto heading=coverageHeading()) snapshot["heading"]=wire(*heading);
  // Where it was reported blocked and still keeps away, the newest
  // kBlockedSent as [x, y, seconds left], with its body's width: a robot
  // at least as wide keeps away too.
  if(objectiveRouteIsGuidance()) {
    snapshot["width"]=std::round(bodyWidth()*100)/100;
    auto spots=coverage_blocked_;
    const double now_s=now().seconds();
    spots.erase(std::remove_if(spots.begin(),spots.end(),
        [&](const BlockedSpot& s){return s.until_s<=now_s;}),spots.end());
    std::sort(spots.begin(),spots.end(),
        [](const BlockedSpot& a,const BlockedSpot& b){return a.until_s>b.until_s;});
    if(spots.size()>kBlockedSent) spots.resize(kBlockedSent);
    if(!spots.empty()) snapshot["blocked"]=Json::array();
    // Seconds left to 10 s: the snapshot is not sent anew every second for them.
    for(const auto& s:spots) snapshot["blocked"].push_back(Json::array({
        std::round(s.at.x()*10)/10,std::round(s.at.y()*10)/10,std::ceil((s.until_s-now_s)/10)*10}));
  }
  // Share spent ground target spots (with Z height) so peers do not revisit dead-end pockets.
  if(objectiveRouteIsGuidance() && !coverage_spent_.empty()) {
    snapshot["spent"]=Json::array();
    const std::size_t start=coverage_spent_.size()>kSpentSent
        ? coverage_spent_.size()-kSpentSent : 0;
    for(std::size_t i=start;i<coverage_spent_.size();++i)
      snapshot["spent"].push_back(Json::array({
          std::round(coverage_spent_[i].x()*10)/10,
          std::round(coverage_spent_[i].y()*10)/10,
          std::round(coverage_spent_[i].z()*10)/10}));
  }
  // Open ground frontiers shared with peers (ground robots only; drone frontiers
  // have no driven ground trail).
  if(objectiveRouteIsGuidance()) {
    snapshot["frontiers"]=Json::array();
    for(const auto& f:sharedFrontiers()) snapshot["frontiers"].push_back(Json::array({
        std::round(f.x()*10)/10,std::round(f.y()*10)/10,std::round(f.z()*10)/10}));
  }
  operator_snapshot["offers"]=Json::array();
  operator_snapshot["results"]=Json::array();
  const auto operator_content=operator_snapshot.dump();
  if(operator_content!=state.last_operator_payload) {
    state.last_operator_payload=operator_content;
    operator_snapshot["sequence"]=++state.operator_sequence;
    std_msgs::msg::String report; report.data=operator_snapshot.dump();
    coverage_failures_pub_->publish(report);
  }
  snapshot["cells"]=Json::array();
  const auto content=snapshot.dump();
  // Leave room for the adapter's source-bound envelope. Oversized input
  // strings are rejected on admission; bounded work stays in the ledger.
  if(content.size()>60000) return;
  if(content!=state.last_payload) { state.last_payload=content; ++state.sequence; }
  snapshot["sequence"]=state.sequence;
  std_msgs::msg::String message; message.data=snapshot.dump();
  coverage_attempts_pub_->publish(message);
}

void PlannerNode::onCoveragePeerState(std_msgs::msg::String::ConstSharedPtr message) {
  const std::lock_guard<std::recursive_mutex> lock(planner_mutex_);
  if(!coverage_attempts_ || !coverage_ || !coverage_ready_ || !coverage_evidence_ || !mola_map_ ||
      mola_map_->coverageEvidence()!=coverage_evidence_ || !coverageSkeletonReady() ||
      message->data.size()>65536) return;
  try {
    const auto snapshot=Json::parse(message->data);
    const auto source_number=unsignedValue(snapshot.at("source_robot"));
    const auto type_number=unsignedValue(snapshot.at("robot_type"));
    if (!source_number || source_number>static_cast<std::uint64_t>(std::numeric_limits<int>::max()) || type_number>3) return;
    const auto source=static_cast<int>(source_number);
    const auto type=static_cast<unsigned>(type_number);
    const auto boot=unsignedValue(snapshot.at("boot"));
    const auto sequence=unsignedValue(snapshot.at("sequence"));
    if(unsignedValue(snapshot.at("version"))!=1 || source<=0 || source==static_cast<int>(planning_params_.robot_id) ||
        type>3 || !boot || !sequence ||
        snapshot.at("deployment_frame")!=coverage_->revision().deployment_frame ||
        !snapshot.at("offers").is_array() || snapshot.at("offers").size()>kBatch ||
        !snapshot.at("results").is_array() || snapshot.at("results").size()>kBatch) return;
    const auto frame=snapshot.at("deployment_frame").get<std::string>();
    const auto peer_evidence=evidenceFrom(snapshot.at("evidence"),frame);
    if(snapshot.at("component_id").get<std::string>().empty() ||
       snapshot.at("geometry_revision").get<std::string>().empty()) return;
    for(const auto& offer:snapshot.at("offers")) {
      cellFrom(offer.at("cell")); evidenceFrom(offer.at("evidence"),frame);
      const auto token=offer.at("offer_id").get<std::string>();
      const auto prefix=std::to_string(source)+":"+std::to_string(boot)+":";
      if(token.rfind(prefix,0)!=0 || token.size()>128 ||
          !unsignedValue(offer.at("eligible_types")) || unsignedValue(offer.at("eligible_types"))>15 ||
          offer.at("component_id").get<std::string>().empty() ||
          offer.at("geometry_revision").get<std::string>().empty()) return;
    }
    for(const auto& result:snapshot.at("results")) {
      cellFrom(result.at("cell")); evidenceFrom(result.at("evidence"),frame);
      if(!unsignedValue(result.at("source_robot")) ||
          unsignedValue(result.at("source_robot"))>static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
          result.at("component_id").get<std::string>().empty() ||
          result.at("geometry_revision").get<std::string>().empty()) return;
      result.at("terminal").get<bool>();
      if(result.at("reason").get<std::string>().empty() ||
          result.at("reason").get<std::string>().size()>128 ||
          result.at("offer_id").get<std::string>().size()>128 ||
          !unsignedValue(result.at("planner_epoch")) || !unsignedValue(result.at("attempt_sequence"))) return;
    }
    auto& state=*coverage_attempts_;
    if(!state.peers.count(source) && state.peers.size()>=32) return;
    auto& peer=state.peers[source];
    // The same snapshot, sent again: the robot is still where it said.
    if(peer.boot==boot && sequence==peer.sequence) peer.received_s=now().seconds();
    if(peer.retired.count(boot) || (peer.boot==boot && sequence<=peer.sequence) ||
        (peer.boot==boot && peer.snapshot.at("robot_type")!=snapshot.at("robot_type"))) return;
    if(peer.boot && peer.boot!=boot) {
      if(peer.retired.size()>=32) return;
      peer.retired.insert(peer.boot);
    }
    const bool changed=peer.boot && (peer.boot!=boot ||
        peer.snapshot.at("evidence")!=snapshot.at("evidence") ||
        peer.snapshot.at("component_id")!=snapshot.at("component_id") ||
        peer.snapshot.at("geometry_revision")!=snapshot.at("geometry_revision"));
    if(changed) for(const auto& [id,cell]:coverage_->cells())
      for(unsigned t=0;t<cell.failures.size();++t)
        if(cell.failures[t].attempt.source_robot==source) coverage_->withdrawFailure(id,t);
    peer.boot=boot; peer.sequence=sequence; peer.snapshot=snapshot;
    peer.received_s=peer.accepted_s=now().seconds();
    for(const auto& result:snapshot.at("results")) {
      if(result.at("source_robot")!=planning_params_.robot_id || !result.at("terminal").get<bool>()) continue;
      const auto id=cellFrom(result.at("cell"));
      const auto offer=state.offers.find(id);
      const auto* cell=coverage_->find(id);
      const auto own_bit=std::uint32_t{1}<<type;
      const auto result_evidence=evidenceFrom(result.at("evidence"),frame);
      if(offer==state.offers.end() || offer->second.wire.at("offer_id")!=result.at("offer_id") ||
          !cell || !cell->evidence || !cell->work_complete ||
          !sameEvidence(*cell->evidence,offer->second.evidence) ||
          !(offer->second.wire.at("eligible_types").get<std::uint32_t>() & own_bit) ||
          result_evidence.map_epoch!=peer_evidence.map_epoch ||
          !mgg::sameCoverageSolution(result_evidence,peer_evidence) ||
          result.at("component_id")!=snapshot.at("component_id") ||
          result.at("geometry_revision")!=snapshot.at("geometry_revision")) continue;
      mgg::CoverageAttempt attempt{source,result.at("reason").get<std::string>(),
          result.at("planner_epoch").get<std::uint64_t>(),result.at("attempt_sequence").get<std::uint64_t>(),
          result.at("offer_id").get<std::string>(),result_evidence};
      coverage_->reportFailure(id,*cell->evidence,type,true,now().seconds(),tour_params_.route_retry_s,attempt);
    }
    publishCoverageAttempts();
  } catch(const std::exception&) { return; }
}
} // namespace mgg_ros
