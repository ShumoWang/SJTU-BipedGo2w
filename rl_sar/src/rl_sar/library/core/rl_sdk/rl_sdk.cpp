/*
 * Copyright (c) 2024-2025 Ziqi Fan
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rl_sdk.hpp"

#include <cmath>

void RL::StateController(const RobotState<float>* state, RobotCommand<float>* command)
{
    auto updateState = [&](std::shared_ptr<FSMState> statePtr)
    {
        if (auto rl_fsm_state = std::dynamic_pointer_cast<RLFSMState>(statePtr))
        {
            rl_fsm_state->fsm_state = state;
            rl_fsm_state->fsm_command = command;
        }
    };
    for (auto& pair : fsm.states_)
    {
        updateState(pair.second);
    }

    fsm.Run();

    this->motiontime++;

    if (this->control.current_keyboard == Input::Keyboard::W)
    {
        this->control.x += 0.1f;
    }
    if (this->control.current_keyboard == Input::Keyboard::S)
    {
        this->control.x -= 0.1f;
    }
    if (this->control.current_keyboard == Input::Keyboard::A)
    {
        this->control.y += 0.1f;
    }
    if (this->control.current_keyboard == Input::Keyboard::D)
    {
        this->control.y -= 0.1f;
    }
    if (this->control.current_keyboard == Input::Keyboard::Q)
    {
        this->control.yaw += 0.1f;
    }
    if (this->control.current_keyboard == Input::Keyboard::E)
    {
        this->control.yaw -= 0.1f;
    }
    if (this->control.current_keyboard == Input::Keyboard::Space)
    {
        this->control.x = 0.0f;
        this->control.y = 0.0f;
        this->control.yaw = 0.0f;
    }
    if (this->control.current_keyboard == Input::Keyboard::N || this->control.current_gamepad == Input::Gamepad::X)
    {
        this->control.navigation_mode = !this->control.navigation_mode;
        std::cout << std::endl << LOGGER::INFO << "Navigation mode: " << (this->control.navigation_mode ? "ON" : "OFF") << std::endl;
    }
}

std::vector<float> RL::ComputeObservation()
{
    std::vector<std::vector<float>> obs_list;
    std::vector<float> tracking_dof_pos = this->obs.dof_pos;
    // Wheels are continuous joints, so their absolute angle is meaningless and grows as the robot drives.
    // Policies trained with wheel-masked observations (robot_lab style; whole_body_tracking default since
    // 2026-12-19) see 0 for every wheel joint position: set mask_wheel_position_obs: true for them.
    // Older policies were trained on raw wheel angles and keep the previous behaviour below.
    const bool mask_wheel_position = this->params.Get<bool>("mask_wheel_position_obs", false);
    const std::vector<int> wheel_indices = this->params.Get<std::vector<int>>("wheel_indices");
    const auto zero_wheel_positions = [&](std::vector<float> &values, size_t offset)
    {
        for (int wheel_index : wheel_indices)
        {
            values[offset + wheel_index] = 0.0f;
        }
    };
    if (this->hoi_motion_loader && !mask_wheel_position)
    {
        const float wheel_position_period = this->params.Get<float>("wheel_position_period");
        for (int wheel_index : this->params.Get<std::vector<int>>("wheel_indices"))
        {
            tracking_dof_pos[wheel_index] = std::remainder(tracking_dof_pos[wheel_index], wheel_position_period);
        }
    }

    for (const std::string &observation : this->params.Get<std::vector<std::string>>("observations"))
    {
        // ============= Base Observations =============
        if (observation == "lin_vel")
        {
            obs_list.push_back(this->obs.lin_vel * this->params.Get<float>("lin_vel_scale"));
        }
        else if (observation == "ang_vel")
        {
            // In ROS1 Gazebo, the coordinate system for angular velocity is in the world coordinate system.
            // In ROS2 Gazebo, mujoco and real robot, the coordinate system for angular velocity is in the body coordinate system.
            if (this->ang_vel_axis == "body")
            {
                obs_list.push_back(this->obs.ang_vel * this->params.Get<float>("ang_vel_scale"));
            }
            else if (this->ang_vel_axis == "world")
            {
                obs_list.push_back(QuatRotateInverse(this->obs.base_quat, this->obs.ang_vel) * this->params.Get<float>("ang_vel_scale"));
            }
        }
        else if (observation == "gravity_vec")
        {
            obs_list.push_back(QuatRotateInverse(this->obs.base_quat, this->obs.gravity_vec));
        }
        else if (observation == "commands")
        {
            obs_list.push_back(this->obs.commands * this->params.Get<std::vector<float>>("commands_scale"));
        }
        else if (observation == "dof_pos")
        {
            std::vector<float> dof_pos_rel = this->obs.dof_pos - this->params.Get<std::vector<float>>("default_dof_pos");
            for (int i : this->params.Get<std::vector<int>>("wheel_indices"))
            {
                dof_pos_rel[i] = 0.0f;
            }
            obs_list.push_back(dof_pos_rel * this->params.Get<float>("dof_pos_scale"));
        }
        else if (observation == "dof_vel")
        {
            obs_list.push_back(this->obs.dof_vel * this->params.Get<float>("dof_vel_scale"));
        }
        else if (observation == "actions")
        {
            obs_list.push_back(this->obs.actions);
        }
        // ============= Other Observations =============
        else if (observation == "whole_body_tracking/motion_command")
        {
            std::vector<float> motion_cmd;
            if (this->hoi_motion_loader)
            {
                auto joint_pos = this->hoi_motion_loader->GetJointPos();
                auto joint_vel = this->hoi_motion_loader->GetJointVel();
                motion_cmd.insert(motion_cmd.end(), joint_pos.begin(), joint_pos.end());
                motion_cmd.insert(motion_cmd.end(), joint_vel.begin(), joint_vel.end());
            }
            else if (this->motion_loader)
            {
                auto joint_pos_sdk = this->motion_loader->GetJointPos();
                auto joint_vel_sdk = this->motion_loader->GetJointVel();
                auto joint_mapping = this->params.Get<std::vector<int>>("joint_mapping");
                std::vector<float> joint_pos_training(joint_mapping.size());
                std::vector<float> joint_vel_training(joint_mapping.size());
                for (size_t i = 0; i < joint_mapping.size(); ++i)
                {
                    joint_pos_training[i] = joint_pos_sdk[joint_mapping[i]];
                    joint_vel_training[i] = joint_vel_sdk[joint_mapping[i]];
                }
                motion_cmd.insert(motion_cmd.end(), joint_pos_training.begin(), joint_pos_training.end());
                motion_cmd.insert(motion_cmd.end(), joint_vel_training.begin(), joint_vel_training.end());
            }
            else
            {
                motion_cmd.resize(this->params.Get<int>("num_of_dofs") * 2, 0.0f);
            }
            if (mask_wheel_position)
            {
                zero_wheel_positions(motion_cmd, 0);  // first half is the reference joint_pos
            }
            obs_list.push_back(motion_cmd);
        }
        else if (observation == "whole_body_tracking/motion_anchor_pos_b")
        {
            std::vector<float> anchor_pos(3, 0.0f);
            if (this->hoi_motion_loader)
            {
                const auto position_error_w = this->hoi_motion_loader->GetAnchorPos() - this->obs.base_pos;
                anchor_pos = QuatRotateInverse(this->obs.base_quat, position_error_w);
            }
            obs_list.push_back(anchor_pos);
        }
        else if (observation == "whole_body_tracking/motion_anchor_ori_b")
        {
            std::vector<float> anchor_ori(6, 0.0f);
            if (this->hoi_motion_loader)
            {
                const auto relative_quat = QuaternionMultiply(
                    QuaternionConjugate(this->obs.base_quat),
                    this->hoi_motion_loader->GetAnchorQuat()
                );
                anchor_ori = MatrixFirstTwoColumns(QuaternionToRotationMatrix(relative_quat));
            }
            else if (this->motion_loader)
            {
                auto waist_sdk_indices = this->params.Get<std::vector<int>>("waist_joint_indices");
                std::vector<float> waist_angles = {
                    this->obs.dof_pos[InverseJointMapping(waist_sdk_indices[0])],
                    this->obs.dof_pos[InverseJointMapping(waist_sdk_indices[1])],
                    this->obs.dof_pos[InverseJointMapping(waist_sdk_indices[2])]
                };
                std::vector<float> robot_torso_quat_w = MotionLoader::ComputeTorsoQuat(this->obs.base_quat, waist_angles);
                std::vector<float> ref_torso_quat_w = this->motion_loader->GetAnchorQuat();
                std::vector<float> init_quat = this->motion_loader->GetInitQuat();
                std::vector<float> motion_anchor_quat_w = QuaternionMultiply(init_quat, ref_torso_quat_w);
                std::vector<float> robot_quat_inv = QuaternionConjugate(robot_torso_quat_w);
                std::vector<float> relative_quat = QuaternionMultiply(robot_quat_inv, motion_anchor_quat_w);
                std::vector<float> rot_matrix = QuaternionToRotationMatrix(relative_quat);
                anchor_ori = MatrixFirstTwoColumns(rot_matrix);
            }
            obs_list.push_back(anchor_ori);
        }
        else if (observation == "whole_body_tracking/base_lin_vel")
        {
            obs_list.push_back(this->obs.lin_vel);
        }
        else if (observation == "whole_body_tracking/base_ang_vel")
        {
            obs_list.push_back(this->obs.ang_vel);
        }
        else if (observation == "whole_body_tracking/cube_pos_b")
        {
            const auto object_error_w = this->obs.object_pos - this->obs.base_pos;
            obs_list.push_back(QuatRotateInverse(this->obs.base_quat, object_error_w));
        }
        else if (observation == "whole_body_tracking/cube_quat_b")
        {
            auto relative_quat = QuaternionNormalize(QuaternionMultiply(
                QuaternionConjugate(this->obs.base_quat), this->obs.object_quat));
            if (relative_quat[0] < 0.0f)
            {
                relative_quat = relative_quat * -1.0f;
            }
            obs_list.push_back(relative_quat);
        }
        else if (observation == "whole_body_tracking/future_motion_anchor_pos_b")
        {
            std::vector<float> values;
            const auto times = this->params.Get<std::vector<float>>("future_observation_times");
            values.reserve(times.size() * 3);
            if (this->hoi_motion_loader)
            {
                for (float time : times)
                {
                    const auto position_error_w = this->hoi_motion_loader->GetFutureAnchorPos(time) - this->obs.base_pos;
                    const auto position_b = QuatRotateInverse(this->obs.base_quat, position_error_w);
                    values.insert(values.end(), position_b.begin(), position_b.end());
                }
            }
            else values.resize(times.size() * 3, 0.0f);
            obs_list.push_back(values);
        }
        else if (observation == "whole_body_tracking/future_motion_anchor_ori_b")
        {
            std::vector<float> values;
            const auto times = this->params.Get<std::vector<float>>("future_observation_times");
            values.reserve(times.size() * 6);
            if (this->hoi_motion_loader)
            {
                for (float time : times)
                {
                    const auto relative_quat = QuaternionMultiply(
                        QuaternionConjugate(this->obs.base_quat),
                        this->hoi_motion_loader->GetFutureAnchorQuat(time));
                    const auto ori_6d = MatrixFirstTwoColumns(QuaternionToRotationMatrix(relative_quat));
                    values.insert(values.end(), ori_6d.begin(), ori_6d.end());
                }
            }
            else values.resize(times.size() * 6, 0.0f);
            obs_list.push_back(values);
        }
        else if (observation == "whole_body_tracking/future_object_pos_b")
        {
            std::vector<float> values;
            const auto times = this->params.Get<std::vector<float>>("future_observation_times");
            values.reserve(times.size() * 3);
            if (this->hoi_motion_loader)
            {
                for (float time : times)
                {
                    const auto position_error_w = this->hoi_motion_loader->GetFutureObjectPos(time) - this->obs.base_pos;
                    const auto position_b = QuatRotateInverse(this->obs.base_quat, position_error_w);
                    values.insert(values.end(), position_b.begin(), position_b.end());
                }
            }
            else values.resize(times.size() * 3, 0.0f);
            obs_list.push_back(values);
        }
        else if (observation == "whole_body_tracking/future_object_ori_b")
        {
            std::vector<float> values;
            const auto times = this->params.Get<std::vector<float>>("future_observation_times");
            values.reserve(times.size() * 6);
            if (this->hoi_motion_loader)
            {
                for (float time : times)
                {
                    const auto relative_quat = QuaternionMultiply(
                        QuaternionConjugate(this->obs.base_quat),
                        this->hoi_motion_loader->GetFutureObjectQuat(time));
                    const auto ori_6d = MatrixFirstTwoColumns(QuaternionToRotationMatrix(relative_quat));
                    values.insert(values.end(), ori_6d.begin(), ori_6d.end());
                }
            }
            else values.resize(times.size() * 6, 0.0f);
            obs_list.push_back(values);
        }
        else if (observation == "whole_body_tracking/future_joint_pos_rel")
        {
            std::vector<float> values;
            const auto times = this->params.Get<std::vector<float>>("future_observation_times");
            values.reserve(times.size() * this->obs.dof_pos.size());
            if (this->hoi_motion_loader)
            {
                for (float time : times)
                {
                    auto position_delta = this->hoi_motion_loader->GetFutureJointPos(time) - tracking_dof_pos;
                    if (mask_wheel_position)
                    {
                        zero_wheel_positions(position_delta, 0);
                    }
                    values.insert(values.end(), position_delta.begin(), position_delta.end());
                }
            }
            else values.resize(times.size() * this->obs.dof_pos.size(), 0.0f);
            obs_list.push_back(values);
        }
        else if (observation == "whole_body_tracking/future_joint_vel_rel")
        {
            std::vector<float> values;
            const auto times = this->params.Get<std::vector<float>>("future_observation_times");
            values.reserve(times.size() * this->obs.dof_vel.size());
            if (this->hoi_motion_loader)
            {
                for (float time : times)
                {
                    const auto velocity_delta = this->hoi_motion_loader->GetFutureJointVel(time) - this->obs.dof_vel;
                    values.insert(values.end(), velocity_delta.begin(), velocity_delta.end());
                }
            }
            else values.resize(times.size() * this->obs.dof_vel.size(), 0.0f);
            obs_list.push_back(values);
        }
        else if (observation == "whole_body_tracking/joint_pos")
        {
            std::vector<float> joint_pos_rel = tracking_dof_pos - this->params.Get<std::vector<float>>("default_dof_pos");
            if (mask_wheel_position)
            {
                zero_wheel_positions(joint_pos_rel, 0);
            }
            obs_list.push_back(joint_pos_rel);
        }
        else if (observation == "whole_body_tracking/joint_vel")
        {
            obs_list.push_back(this->obs.dof_vel);
        }
        else if (observation == "whole_body_tracking/actions")
        {
            obs_list.push_back(this->obs.actions);
        }
        else if (observation == "RoboMimic_Deploy/phase")
        {
            float motion_time = this->episode_length_buf * this->params.Get<float>("dt") * this->params.Get<int>("decimation");
            float count = motion_time;
            float phase = count / this->motion_length;
            std::vector<float> phase_vec = {phase};
            obs_list.push_back(phase_vec);
        }
    }

    this->obs_dims.clear();
    for (const auto& obs : obs_list)
    {
       this->obs_dims.push_back(obs.size());
    }

    std::vector<float> obs;
    for (const auto& obs_vec : obs_list)
    {
        obs.insert(obs.end(), obs_vec.begin(), obs_vec.end());
    }
    std::vector<float> clamped_obs = clamp(obs, -this->params.Get<float>("clip_obs"), this->params.Get<float>("clip_obs"));
    return clamped_obs;
}

void RL::InitObservations()
{
    this->obs.base_pos = {0.0f, 0.0f, 0.0f};
    this->obs.lin_vel = {0.0f, 0.0f, 0.0f};
    this->obs.ang_vel = {0.0f, 0.0f, 0.0f};
    this->obs.gravity_vec = {0.0f, 0.0f, -1.0f};
    this->obs.commands = this->params.Get<std::vector<float>>("default_commands");
    this->obs.base_quat = {0.0f, 0.0f, 0.0f, 1.0f};
    this->obs.dof_pos = this->params.Get<std::vector<float>>("default_dof_pos");
    this->obs.dof_vel.clear();
    this->obs.dof_vel.resize(this->params.Get<int>("num_of_dofs"), 0.0f);
    this->obs.actions.clear();
    this->obs.actions.resize(this->params.Get<int>("num_of_dofs"), 0.0f);
    this->obs.object_pos = {0.0f, 0.0f, 0.0f};
    this->obs.object_quat = {1.0f, 0.0f, 0.0f, 0.0f};
    const auto initial_observation = this->ComputeObservation();
    const int expected_observations = this->params.Get<int>("num_observations");
    if (expected_observations > 0 && initial_observation.size() != static_cast<size_t>(expected_observations))
    {
        throw std::runtime_error(
            "Observation size mismatch: config expects " + std::to_string(expected_observations) +
            ", constructed " + std::to_string(initial_observation.size())
        );
    }
}

void RL::InitOutputs()
{
    int num_of_dofs = this->params.Get<int>("num_of_dofs");
    this->output_dof_tau.clear();
    this->output_dof_tau.resize(num_of_dofs, 0.0f);
    this->output_dof_pos = this->params.Get<std::vector<float>>("default_dof_pos");
    this->output_dof_vel.clear();
    this->output_dof_vel.resize(num_of_dofs, 0.0f);
}

void RL::InitControl()
{
    this->control.x = 0.0f;
    this->control.y = 0.0f;
    this->control.yaw = 0.0f;
}

void RL::InitJointNum(size_t num_joints)
{
    this->robot_state.motor_state.resize(num_joints);
    this->start_state.motor_state.resize(num_joints);
    this->now_state.motor_state.resize(num_joints);
    this->robot_command.motor_command.resize(num_joints);
}

void RL::InitRL(std::string robot_config_path)
{
    std::lock_guard<std::mutex> lock(this->model_mutex);

    this->ReadYaml(robot_config_path, "config.yaml");

    // init joint num first
    this->InitJointNum(this->params.Get<int>("num_of_dofs"));

    // init rl
    this->InitObservations();
    this->InitOutputs();
    this->InitControl();

    // init obs history
    const auto& observations_history = this->params.Get<std::vector<int>>("observations_history");  // avoid dangling reference
    if (!observations_history.empty())
    {
        int history_length = *std::max_element(observations_history.begin(), observations_history.end()) + 1;
        this->history_obs_buf = ObservationBuffer(1, this->obs_dims, history_length, this->params.Get<std::string>("observations_history_priority"));
    }

    // init model
    std::string model_path = std::string(POLICY_DIR) + "/" + robot_config_path + "/" + this->params.Get<std::string>("model_name");
    this->model = InferenceRuntime::ModelFactory::load_model(model_path);
    if (!this->model)
    {
        throw std::runtime_error("Failed to load model from: " + model_path);
    }
}

void RL::ComputeOutput(const std::vector<float> &actions, std::vector<float> &output_dof_pos, std::vector<float> &output_dof_vel, std::vector<float> &output_dof_tau)
{
    std::vector<float> actions_scaled = actions * this->params.Get<std::vector<float>>("action_scale");
    std::vector<float> pos_actions_scaled = actions_scaled;
    std::vector<float> vel_actions_scaled(actions.size(), 0.0f);
    for (int i : this->params.Get<std::vector<int>>("wheel_indices"))
    {
        pos_actions_scaled[i] = 0.0f;
        vel_actions_scaled[i] = actions_scaled[i];
    }
    std::vector<float> all_actions_scaled = pos_actions_scaled + vel_actions_scaled;
    output_dof_pos = pos_actions_scaled + this->params.Get<std::vector<float>>("default_dof_pos");
    output_dof_vel = vel_actions_scaled;
    output_dof_tau = this->params.Get<std::vector<float>>("rl_kp") * (all_actions_scaled + this->params.Get<std::vector<float>>("default_dof_pos") - this->obs.dof_pos) - this->params.Get<std::vector<float>>("rl_kd") * this->obs.dof_vel;
    output_dof_tau = clamp(output_dof_tau, -this->params.Get<std::vector<float>>("torque_limits"), this->params.Get<std::vector<float>>("torque_limits"));
}

int RL::InverseJointMapping(int idx) const
{
    auto joint_mapping = this->params.Get<std::vector<int>>("joint_mapping");
    for (size_t i = 0; i < joint_mapping.size(); ++i) {
        if (joint_mapping[i] == idx) return (int)i;
    }
    return -1;
}

void RL::TorqueProtect(const std::vector<float>& origin_output_dof_tau)
{
    std::vector<int> out_of_range_indices;
    std::vector<float> out_of_range_values;
    for (size_t i = 0; i < origin_output_dof_tau.size(); ++i)
    {
        float torque_value = origin_output_dof_tau[i];
        float limit_lower = -this->params.Get<std::vector<float>>("torque_limits")[i];
        float limit_upper = this->params.Get<std::vector<float>>("torque_limits")[i];

        if (torque_value < limit_lower || torque_value > limit_upper)
        {
            out_of_range_indices.push_back(i);
            out_of_range_values.push_back(torque_value);
        }
    }
    if (!out_of_range_indices.empty())
    {
        for (size_t i = 0; i < out_of_range_indices.size(); ++i)
        {
            int index = out_of_range_indices[i];
            float value = out_of_range_values[i];
            float limit_lower = -this->params.Get<std::vector<float>>("torque_limits")[index];
            float limit_upper = this->params.Get<std::vector<float>>("torque_limits")[index];

            std::cout << LOGGER::WARNING << "Torque(" << index + 1 << ")=" << value << " out of range(" << limit_lower << ", " << limit_upper << ")" << std::endl;
        }
        // Just a reminder, no protection
        // this->control.SetKeyboard(Input::Keyboard::P);
        std::cout << LOGGER::INFO << "Switching to STATE_POS_GETDOWN"<< std::endl;
    }
}

void RL::AttitudeProtect(const std::vector<float> &quaternion, float pitch_threshold, float roll_threshold)
{
    // Use QuaternionToEuler from vector_math.hpp
    std::vector<float> euler = QuaternionToEuler(quaternion);
    float roll = euler[0] * 57.2958f;   // Convert to degrees
    float pitch = euler[1] * 57.2958f;

    if (std::fabs(roll) > roll_threshold)
    {
        this->control.SetKeyboard(Input::Keyboard::P);
        std::cout << LOGGER::WARNING << "Roll exceeds " << roll_threshold << " degrees. Current: " << roll << " degrees." << std::endl;
    }
    if (std::fabs(pitch) > pitch_threshold)
    {
        this->control.SetKeyboard(Input::Keyboard::P);
        std::cout << LOGGER::WARNING << "Pitch exceeds " << pitch_threshold << " degrees. Current: " << pitch << " degrees." << std::endl;
    }
}

#include <termios.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>

static int kbhit()
{
    static bool initialized = false;
    static termios original_term;

    // Initialize terminal to non-canonical mode on first call
    if (!initialized)
    {
        tcgetattr(STDIN_FILENO, &original_term);

        termios new_term = original_term;
        new_term.c_lflag &= ~(ICANON | ECHO);  // Disable canonical mode and echo
        new_term.c_cc[VMIN] = 0;   // Non-blocking read
        new_term.c_cc[VTIME] = 0;  // No timeout

        tcsetattr(STDIN_FILENO, TCSANOW, &new_term);

        // Register cleanup function to restore terminal on exit
        static bool cleanup_registered = false;
        if (!cleanup_registered)
        {
            std::atexit([]() {
                tcsetattr(STDIN_FILENO, TCSANOW, &original_term);
            });
            cleanup_registered = true;
        }

        initialized = true;
    }

    // Non-blocking read of a single character
    char c;
    int result = read(STDIN_FILENO, &c, 1);

    return (result == 1) ? (unsigned char)c : -1;
}

bool RL::HandleKeyboardKey(int key)
{
    switch (key)
    {
    case '0': this->control.SetKeyboard(Input::Keyboard::Num0); return true;
    case '1': this->control.SetKeyboard(Input::Keyboard::Num1); return true;
    case '2': this->control.SetKeyboard(Input::Keyboard::Num2); return true;
    case '3': this->control.SetKeyboard(Input::Keyboard::Num3); return true;
    case '4': this->control.SetKeyboard(Input::Keyboard::Num4); return true;
    case '5': this->control.SetKeyboard(Input::Keyboard::Num5); return true;
    case '6': this->control.SetKeyboard(Input::Keyboard::Num6); return true;
    case '7': this->control.SetKeyboard(Input::Keyboard::Num7); return true;
    case '8': this->control.SetKeyboard(Input::Keyboard::Num8); return true;
    case '9': this->control.SetKeyboard(Input::Keyboard::Num9); return true;
    case 'a': case 'A': this->control.SetKeyboard(Input::Keyboard::A); return true;
    case 'b': case 'B': this->control.SetKeyboard(Input::Keyboard::B); return true;
    case 'c': case 'C': this->control.SetKeyboard(Input::Keyboard::C); return true;
    case 'd': case 'D': this->control.SetKeyboard(Input::Keyboard::D); return true;
    case 'e': case 'E': this->control.SetKeyboard(Input::Keyboard::E); return true;
    case 'f': case 'F': this->control.SetKeyboard(Input::Keyboard::F); return true;
    case 'g': case 'G': this->control.SetKeyboard(Input::Keyboard::G); return true;
    case 'h': case 'H': this->control.SetKeyboard(Input::Keyboard::H); return true;
    case 'i': case 'I': this->control.SetKeyboard(Input::Keyboard::I); return true;
    case 'j': case 'J': this->control.SetKeyboard(Input::Keyboard::J); return true;
    case 'k': case 'K': this->control.SetKeyboard(Input::Keyboard::K); return true;
    case 'l': case 'L': this->control.SetKeyboard(Input::Keyboard::L); return true;
    case 'm': case 'M': this->control.SetKeyboard(Input::Keyboard::M); return true;
    case 'n': case 'N': this->control.SetKeyboard(Input::Keyboard::N); return true;
    case 'o': case 'O': this->control.SetKeyboard(Input::Keyboard::O); return true;
    case 'p': case 'P': this->control.SetKeyboard(Input::Keyboard::P); return true;
    case 'q': case 'Q': this->control.SetKeyboard(Input::Keyboard::Q); return true;
    case 'r': case 'R': this->control.SetKeyboard(Input::Keyboard::R); return true;
    case 's': case 'S': this->control.SetKeyboard(Input::Keyboard::S); return true;
    case 't': case 'T': this->control.SetKeyboard(Input::Keyboard::T); return true;
    case 'u': case 'U': this->control.SetKeyboard(Input::Keyboard::U); return true;
    case 'v': case 'V': this->control.SetKeyboard(Input::Keyboard::V); return true;
    case 'w': case 'W': this->control.SetKeyboard(Input::Keyboard::W); return true;
    case 'x': case 'X': this->control.SetKeyboard(Input::Keyboard::X); return true;
    case 'y': case 'Y': this->control.SetKeyboard(Input::Keyboard::Y); return true;
    case 'z': case 'Z': this->control.SetKeyboard(Input::Keyboard::Z); return true;
    case ' ': this->control.SetKeyboard(Input::Keyboard::Space); return true;
    case '\n': case '\r': this->control.SetKeyboard(Input::Keyboard::Enter); return true;
    default: return false;
    }
}

void RL::KeyboardInterface()
{
    int key = kbhit();
    if (key <= 0 || this->HandleKeyboardKey(key))
    {
        return;
    }

    if (key == 27)
    {
        char seq[2];
        if (read(STDIN_FILENO, &seq[0], 1) == 1)
        {
            if (seq[0] == '[' && read(STDIN_FILENO, &seq[1], 1) == 1)
            {
                switch (seq[1])
                {
                case 'A': this->control.SetKeyboard(Input::Keyboard::Up); break;
                case 'B': this->control.SetKeyboard(Input::Keyboard::Down); break;
                case 'C': this->control.SetKeyboard(Input::Keyboard::Right); break;
                case 'D': this->control.SetKeyboard(Input::Keyboard::Left); break;
                default: break;
                }
            }
            else
            {
                this->control.SetKeyboard(Input::Keyboard::Escape);
            }
        }
        else
        {
            this->control.SetKeyboard(Input::Keyboard::Escape);
        }
    }
}

template <typename T>
std::vector<T> ReadVectorFromYaml(const YAML::Node &node)
{
    std::vector<T> values;
    for (const auto &val : node)
    {
        values.push_back(val.as<T>());
    }
    return values;
}

void RL::ReadYaml(const std::string& file_path, const std::string& file_name)
{
    std::string config_path = std::string(POLICY_DIR) + "/" + file_path + "/" + file_name;
    YAML::Node config;
    try
    {
        config = YAML::LoadFile(config_path)[file_path];
    }
    catch (YAML::BadFile &e)
    {
        std::cout << LOGGER::ERROR << "The file '" << config_path << "' does not exist" << std::endl;
        return;
    }

    for (auto it = config.begin(); it != config.end(); ++it)
    {
        std::string key = it->first.as<std::string>();
        this->params.config_node[key] = it->second;
    }
}

void RL::CSVInit(std::string robot_path)
{
    csv_filename = std::string(POLICY_DIR) + "/" + robot_path + "/motor";

    // Uncomment these lines if need timestamp for file name
    // auto now = std::chrono::system_clock::now();
    // std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    // std::stringstream ss;
    // ss << std::put_time(std::localtime(&now_c), "%Y%m%d%H%M%S");
    // std::string timestamp = ss.str();
    // csv_filename += "_" + timestamp;

    csv_filename += ".csv";
    std::ofstream file(csv_filename.c_str());

    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << "tau_cal_" << i << ","; }
    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << "tau_est_" << i << ","; }
    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << "joint_pos_" << i << ","; }
    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << "joint_pos_target_" << i << ","; }
    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << "joint_vel_" << i << ","; }

    file << std::endl;

    file.close();
}

void RL::CSVLogger(const std::vector<float>& torque, const std::vector<float>& tau_est, const std::vector<float>& joint_pos, const std::vector<float>& joint_pos_target, const std::vector<float>& joint_vel)
{
    std::ofstream file(csv_filename.c_str(), std::ios_base::app);

    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << torque[i] << ","; }
    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << tau_est[i] << ","; }
    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << joint_pos[i] << ","; }
    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << joint_pos_target[i] << ","; }
    for(int i = 0; i < this->params.Get<int>("num_of_dofs"); ++i) { file << joint_vel[i] << ","; }

    file << std::endl;

    file.close();
}

bool RLFSMState::Interpolate(
    float& percent,
    const std::vector<float>& start_pos,
    const std::vector<float>& target_pos,
    float duration_seconds,
    const std::string& description,
    bool use_fixed_gains)
{
    if (percent >= 1.0f)
    {
        return false;
    }

    if (percent == 0.0f)
    {
        float max_diff = 0.0f;
        for (size_t i = 0; i < start_pos.size() && i < target_pos.size(); ++i)
        {
            max_diff = std::max(max_diff, std::abs(start_pos[i] - target_pos[i]));
        }

        if (max_diff < 0.1f)
        {
            percent = 1.0f;
        }
    }

    int required_frames = std::max(1, static_cast<int>(std::ceil(duration_seconds / rl.params.Get<float>("dt"))));
    float step = 1.0f / required_frames;

    percent += step;
    percent = std::min(percent, 1.0f);

    auto kp = use_fixed_gains ? rl.params.Get<std::vector<float>>("fixed_kp") : rl.params.Get<std::vector<float>>("rl_kp");
    auto kd = use_fixed_gains ? rl.params.Get<std::vector<float>>("fixed_kd") : rl.params.Get<std::vector<float>>("rl_kd");

    for (int i = 0; i < rl.params.Get<int>("num_of_dofs"); ++i)
    {
        fsm_command->motor_command.q[i] = (1 - percent) * start_pos[i] + percent * target_pos[i];
        fsm_command->motor_command.dq[i] = 0;
        fsm_command->motor_command.kp[i] = kp[i];
        fsm_command->motor_command.kd[i] = kd[i];
        fsm_command->motor_command.tau[i] = 0;
    }

    if (!description.empty())
    {
        LOGGER::PrintProgress(percent, description);
    }

    if (percent >= 1.0f)
    {
        return false;
    }

    return true;
}

void RLFSMState::RLControl()
{
    std::vector<float> _output_dof_pos, _output_dof_vel;
    if (rl.output_dof_pos_queue.try_pop(_output_dof_pos) && rl.output_dof_vel_queue.try_pop(_output_dof_vel))
    {
        for (int i = 0; i < rl.params.Get<int>("num_of_dofs"); ++i)
        {
            if (!_output_dof_pos.empty())
            {
                fsm_command->motor_command.q[i] = _output_dof_pos[i];
            }
            if (!_output_dof_vel.empty())
            {
                fsm_command->motor_command.dq[i] = _output_dof_vel[i];
            }
            fsm_command->motor_command.kp[i] = rl.params.Get<std::vector<float>>("rl_kp")[i];
            fsm_command->motor_command.kd[i] = rl.params.Get<std::vector<float>>("rl_kd")[i];
            fsm_command->motor_command.tau[i] = 0;
        }
    }
}
