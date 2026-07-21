%% tune_lateral_mpc.m
% ------------------------------------------------------------------------
% 횡방향 MPC 튜닝용 MATLAB 스크립트 (Dynamic Bicycle Model 통일 버전)
%
% MPC 내부 예측모델과 "실제 차량" 시뮬레이션 둘 다 동일한 Dynamic Bicycle
% Model(Rajamani 표준형, m/Izz/Cf/Cr 사용)을 씁니다.
%
% quadprog로 QP를 직접 풀어서(MPC Toolbox의 mpc 객체 미사용), 여기서 찾은
% Q/R/제약 파라미터를 그대로 C++ 쪽에 옮길 수 있게 했습니다.
%
% 필요 툴박스: Optimization Toolbox (quadprog)
% ------------------------------------------------------------------------

clear; clc; close all;

%% ---- 1) 차량 파라미터 (확정/실측 스펙) ----
L         = 3.000;        % 휠베이스 [m]
Lf        = 1.699;        % 무게중심-앞차축 거리 [m]
Lr        = 1.301;        % 무게중심-뒤차축 거리 [m]
m         = 1905.0;       % 질량 [kg]
Izz       = 10000.0;      % 요 관성모멘트 [kg*m^2] - 실측범위 8000~13000, 정밀도 낮음
Cf        = 50000.0;      % 앞타이어 코너링 강성 [N/rad]
Cr        = 120000.0;     % 뒤타이어 코너링 강성 [N/rad]
delta_max = deg2rad(40);  % 최대 조향각 [rad]
max_accel = 3.5;          % 확정 스펙 [m/s^2]
max_decel = 9.0;          % 확정 스펙 [m/s^2] (양수로 표현)

%% ---- 2) 튜닝 파라미터 (여기를 바꿔가면서 실험) ----
Np         = 15;     % 예측 구간
dt         = 0.05;   % 제어 주기 [s]
q_ey       = 8.0;    % e_y 가중치
q_eydot    = 1.0;    % e_y_dot 가중치
q_epsi     = 4.0;    % e_psi 가중치
q_epsidot  = 1.0;    % e_psi_dot 가중치
r_delta    = 2.0;    % 조향각 자체 가중치
r_ddelta   = 15.0;   % 조향 변화율 가중치
ddelta_max = 0.10;   % 스텝당 최대 조향 변화량 [rad]

%% ---- 3) 속도 프로파일 파라미터 ----
max_velocity_kph   = 50.0;
road_friction      = 0.3;
velocity_window    = 15;
use_fixed_speed    = false;
fixed_speed_kph    = 50.0;

%% ---- 4) 경로 로드 ----
path_csv = 'path_smooth.csv';
raw = readmatrix(path_csv);
px = raw(:,1); py = raw(:,2);
n = length(px);

s = zeros(n,1);
for i = 2:n
    s(i) = s(i-1) + hypot(px(i)-px(i-1), py(i)-py(i-1));
end
yaw = zeros(n,1);
for i = 1:n
    i0 = max(i-1,1); i1 = min(i+1,n);
    yaw(i) = atan2(py(i1)-py(i0), px(i1)-px(i0));
end

% ---- 곡률 계산: 원피팅(circle fit) 방식 ----
kappa_fit_window = 15;
kappa = zeros(n,1);
for i = (kappa_fit_window+1):(n-kappa_fit_window)
    st = [px(i-kappa_fit_window), py(i-kappa_fit_window)];
    mid = [px(i), py(i)];
    ed = [px(i+kappa_fit_window-1), py(i+kappa_fit_window-1)];
    dSt = st - mid; dEd = ed - mid;
    Dcom = 2*(dSt(1)*dEd(2) - dSt(2)*dEd(1));
    dSt2 = dot(dSt,dSt); dEd2 = dot(dEd,dEd);
    if abs(Dcom) < 1e-9
        R = Inf;
    else
        U1 = (dEd(2)*dSt2 - dSt(2)*dEd2)/Dcom;
        U2 = (dSt(1)*dEd2 - dEd(1)*dSt2)/Dcom;
        R = sqrt(U1^2+U2^2);
    end
    kappa(i) = sign(Dcom) / max(R, 1e-6);
end
kappa(1:kappa_fit_window) = kappa(kappa_fit_window+1);
kappa(n-kappa_fit_window+1:n) = kappa(n-kappa_fit_window);

max_v = max_velocity_kph/3.6;
vel_profile = max_v * ones(n,1);
g = 9.8;
velocity_window_small = 5;

if n > 2*velocity_window
    for i = (velocity_window+1):(n-velocity_window)
        st = [px(i-velocity_window), py(i-velocity_window)];
        mid = [px(i), py(i)];
        ed = [px(i+velocity_window-1), py(i+velocity_window-1)];
        dSt = st - mid; dEd = ed - mid;
        Dcom = 2*(dSt(1)*dEd(2) - dSt(2)*dEd(1));
        dSt2 = dot(dSt,dSt); dEd2 = dot(dEd,dEd);
        if abs(Dcom) < 1e-9
            R = Inf;
        else
            U1 = (dEd(2)*dSt2 - dSt(2)*dEd2)/Dcom;
            U2 = (dSt(1)*dEd2 - dEd(1)*dSt2)/Dcom;
            R = sqrt(U1^2+U2^2);
        end
        v_big = min(sqrt(R*g*road_friction), max_v);

        i0s = max(i-velocity_window_small, 1);
        i1s = min(i+velocity_window_small-1, n);
        st2 = [px(i0s), py(i0s)];
        ed2 = [px(i1s), py(i1s)];
        dSt2v = st2 - mid; dEd2v = ed2 - mid;
        Dcom2 = 2*(dSt2v(1)*dEd2v(2) - dSt2v(2)*dEd2v(1));
        if abs(Dcom2) < 1e-9
            R_small = Inf;
        else
            dS2 = dot(dSt2v,dSt2v); dE2 = dot(dEd2v,dEd2v);
            u1s = (dEd2v(2)*dS2 - dSt2v(2)*dE2)/Dcom2;
            u2s = (dSt2v(1)*dE2 - dEd2v(1)*dS2)/Dcom2;
            R_small = sqrt(u1s^2+u2s^2);
        end
        v_small = min(sqrt(R_small*g*road_friction), max_v);

        vel_profile(i) = min(v_big, v_small);
    end
end

vel_profile_before_pass = vel_profile;  % 비교용 백업 (역산 전)

% ---- 감속 가능성 역산 (Backward Pass) ----
for i = (n-1):-1:1
    ds_i = s(i+1) - s(i);
    v_reachable = sqrt(vel_profile(i+1)^2 + 2*max_decel*ds_i);
    vel_profile(i) = min(vel_profile(i), v_reachable);
end

% ---- 가속 가능성 순산 (Forward Pass) ----
for i = 2:n
    ds_i = s(i) - s(i-1);
    v_reachable = sqrt(vel_profile(i-1)^2 + 2*max_accel*ds_i);
    vel_profile(i) = min(vel_profile(i), v_reachable);
end

fprintf('경로 로드 완료: %d개 점, 총 길이 %.1f m\n', n, s(end));

%% ---- 4b) 진단용: 경로 전체 곡률/속도 프로파일 시각화 ----
figure('Name','경로 진단 (곡률/속도 프로파일)');
subplot(2,1,1);
plot(s, kappa, 'b'); grid on;
xlabel('arc length s [m]'); ylabel('곡률 kappa [1/m]');
title('경로 전체 곡률');
subplot(2,1,2);
plot(s, vel_profile_before_pass*3.6, 'k--', 'LineWidth', 1); hold on;
plot(s, vel_profile*3.6, 'r', 'LineWidth', 1.2); grid on;
legend('역산 전 (원본)', '역산 후 (backward+forward pass)');
xlabel('arc length s [m]'); ylabel('목표속도 [km/h]');
title('사전계산된 속도 프로파일');

%% ---- 5) 폐루프 시뮬레이션 ----
X = px(1); Y = py(1); Psi = yaw(1);
vy = 0.0; r_yaw = 0.0;
prev_delta = 0.0;
last_idx = 1;

sim_steps = 3600;   % 5000 -> 3600, 한 바퀴 완주 기준으로 맞춤
log_t = zeros(sim_steps,1);
log_ey = zeros(sim_steps,1);
log_eydot = zeros(sim_steps,1);
log_epsi = zeros(sim_steps,1);
log_epsidot = zeros(sim_steps,1);
log_delta = zeros(sim_steps,1);
log_X = zeros(sim_steps,1);
log_Y = zeros(sim_steps,1);
log_v = zeros(sim_steps,1);

NX = 4; NU = 1;

for step = 1:sim_steps
    win_start = max(1, last_idx-50);
    win_end = min(n, last_idx+200);
    dists2 = (px(win_start:win_end)-X).^2 + (py(win_start:win_end)-Y).^2;
    [~, rel_idx] = min(dists2);
    idx = win_start + rel_idx - 1;
    last_idx = idx;

    if use_fixed_speed
        vx = fixed_speed_kph/3.6;
    else
        vx = vel_profile(idx);
    end
    vx = max(vx, 1.0);

    dx = X - px(idx); dy = Y - py(idx);
    e_y = -sin(yaw(idx))*dx + cos(yaw(idx))*dy;
    e_psi = wrapToPi(Psi - yaw(idx));
    e_psi_dot = r_yaw - vx*kappa(idx);
    e_y_dot = vy + vx*e_psi;
    e0 = [e_y; e_y_dot; e_psi; e_psi_dot];

    kappa_ref = zeros(Np,1);
    ds_step = vx*dt;
    s0 = s(idx);
    kidx = idx;
    for k = 1:Np
        target_s = s0 + ds_step*k;
        while kidx < n && s(kidx) < target_s
            kidx = kidx+1;
        end
        kappa_ref(k) = kappa(kidx);
    end

    % ---- Dynamic Bicycle Model 연속시간 A,B,disturbance (Rajamani 표준형) ----
    a22 = -(2*Cf+2*Cr)/(m*vx);
    a23 = (2*Cf+2*Cr)/m;
    a24 = (-2*Cf*Lf+2*Cr*Lr)/(m*vx);
    a42 = -(2*Cf*Lf-2*Cr*Lr)/(Izz*vx);
    a43 = (2*Cf*Lf-2*Cr*Lr)/Izz;
    a44 = -(2*Cf*Lf^2+2*Cr*Lr^2)/(Izz*vx);

    Ac = [0, 1,   0, 0;
          0, a22, a23, a24;
          0, 0,   0, 1;
          0, a42, a43, a44];
    Bc = [0; 2*Cf/m; 0; 2*Cf*Lf/Izz];
    b2 = [0; -(2*Cf*Lf-2*Cr*Lr)/(m*vx) - vx; 0; -(2*Cf*Lf^2+2*Cr*Lr^2)/(Izz*vx)];

    Maug = expm(dt * [Ac, Bc, b2; zeros(2,6)]);
    A  = Maug(1:4, 1:4);
    B  = Maug(1:4, 5);
    Bd2 = Maug(1:4, 6);

    n_state = Np*NX;
    n_input = Np*NU;
    ntot = n_state + n_input;

    H = zeros(ntot, ntot);
    qdiag = [q_ey, q_eydot, q_epsi, q_epsidot];
    for k = 0:Np-1
        for j = 1:NX
            H(k*NX+j, k*NX+j) = 2*qdiag(j);
        end
    end
    for k = 0:Np-1
        idxu = n_state + k*NU + 1;
        H(idxu, idxu) = H(idxu, idxu) + 2*r_delta;
    end
    for k = 0:Np-1
        idxu_k = n_state + k*NU + 1;
        H(idxu_k, idxu_k) = H(idxu_k, idxu_k) + 2*r_ddelta;
        if k > 0
            idxu_km1 = n_state + (k-1)*NU + 1;
            H(idxu_km1, idxu_km1) = H(idxu_km1, idxu_km1) + 2*r_ddelta;
            H(idxu_k, idxu_km1) = H(idxu_k, idxu_km1) - 2*r_ddelta;
            H(idxu_km1, idxu_k) = H(idxu_km1, idxu_k) - 2*r_ddelta;
        end
    end
    H = (H+H')/2;

    f = zeros(ntot,1);
    f(n_state+1) = -2*r_ddelta*prev_delta;

    n_eq = n_state;
    Aeq = zeros(n_eq, ntot);
    beq = zeros(n_eq,1);
    row = 1;
    for k = 0:Np-1
        for j = 1:NX
            Aeq(row+j-1, k*NX+j) = 1;
        end
        if k > 0
            prevb = (k-1)*NX;
            Aeq(row:row+NX-1, prevb+1:prevb+NX) = Aeq(row:row+NX-1, prevb+1:prevb+NX) - A;
        end
        uidx = n_state + k*NU + 1;
        Aeq(row:row+NX-1, uidx) = -B;

        psi_dot_des = vx*kappa_ref(k+1);
        d_k = Bd2*psi_dot_des;
        rhs = d_k;
        if k == 0
            rhs = rhs + A*e0;
        end
        beq(row:row+NX-1) = rhs;
        row = row+NX;
    end

    lb = -inf(ntot,1); ub = inf(ntot,1);
    for k = 0:Np-1
        uidx = n_state + k*NU + 1;
        lb(uidx) = -delta_max; ub(uidx) = delta_max;
    end
    n_rate = Np;
    Aineq = zeros(2*n_rate, ntot);
    bineq = zeros(2*n_rate,1);
    rr = 1;
    for k = 0:Np-1
        uidx = n_state + k*NU + 1;
        if k == 0
            Aineq(rr,   uidx) = 1;  bineq(rr)   =  ddelta_max + prev_delta;
            Aineq(rr+1, uidx) = -1; bineq(rr+1) =  ddelta_max - prev_delta;
        else
            uidx_prev = n_state + (k-1)*NU + 1;
            Aineq(rr,   uidx) = 1;  Aineq(rr,   uidx_prev) = -1; bineq(rr)   = ddelta_max;
            Aineq(rr+1, uidx) = -1; Aineq(rr+1, uidx_prev) = 1;  bineq(rr+1) = ddelta_max;
        end
        rr = rr+2;
    end

    opts = optimoptions('quadprog','Display','none');
    [z, ~, exitflag] = quadprog(H, f, Aineq, bineq, Aeq, beq, lb, ub, [], opts);

    if exitflag <= 0
        delta_cmd = prev_delta;
    else
        delta_cmd = z(n_state+1);
    end
    prev_delta = delta_cmd;

    log_t(step) = step*dt;
    log_ey(step) = e_y; log_eydot(step) = e_y_dot;
    log_epsi(step) = e_psi; log_epsidot(step) = e_psi_dot;
    log_delta(step) = delta_cmd;
    log_X(step) = X; log_Y(step) = Y;
    log_v(step) = vx;

    Fyf = Cf*(delta_cmd - (vy+Lf*r_yaw)/vx);
    Fyr = Cr*(-(vy-Lr*r_yaw)/vx);
    vy_dot = (Fyf+Fyr)/m - vx*r_yaw;
    r_dot  = (Lf*Fyf - Lr*Fyr)/Izz;

    X = X + dt*(vx*cos(Psi) - vy*sin(Psi));
    Y = Y + dt*(vx*sin(Psi) + vy*cos(Psi));
    Psi = Psi + dt*r_yaw;
    vy = vy + dt*vy_dot;
    r_yaw = r_yaw + dt*r_dot;
end

%% ---- 6) 결과 시각화 ----
figure('Name','MPC 튜닝 결과 (Dynamic Bicycle Model)');

subplot(2,2,[1 3]);
plot(px, py, 'k--', 'LineWidth', 1); hold on;
plot(log_X, log_Y, 'r-', 'LineWidth', 1.5);
legend('레퍼런스 경로','실제 주행 궤적'); axis equal; grid on;
title('궤적 비교');

subplot(2,2,2);
plot(log_t, log_ey, 'b'); hold on;
plot(log_t, rad2deg(log_epsi)/10, 'r');
legend('e_y [m]','e_{\psi} [deg/10]'); grid on;
title('횡방향/헤딩 오차'); xlabel('시간 [s]');

subplot(2,2,4);
plot(log_t, rad2deg(log_delta), 'm'); grid on;
title('조향각 명령 [deg]');
xlabel('시간 [s]');

fprintf('\n=== 요약 ===\n');
fprintf('e_y RMS: %.3f m, max |e_y|: %.3f m\n', rms(log_ey), max(abs(log_ey)));
fprintf('delta 변화율 RMS: %.4f rad/step\n', rms(diff(log_delta)));