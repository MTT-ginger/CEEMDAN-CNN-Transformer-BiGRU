%% 清空环境变量
warning off;             % 关闭报警信息
close all;               % 关闭开启的图窗
clear;                   % 清空变量
clc;                     % 清空命令行

%% 导入路径
addpath('CEEMDAN(完全自适应噪声集合经验模态分解)\' );

%% 设置采样参数
fs = 4;                  % 采样频率
Ts = 1/fs;               % 采样周期
STA = 1;                 % 采样起始位置

%% 导入数据
data = xlsread('NCM2.xlsx');  
da = data(:, end);     % 选择数据集的最后一列
L = length(da);        % 采样点数
t = (0:L-1) * Ts;        % 时间序列

plot(da);
title('原始信号')
set(gcf,'color','w')

%% CEEMDAN分解
Nstd = 0.2;
NR = 500;
MaxIter = 5000;
[anmodes, ~] = ceemdan(da', Nstd, NR, MaxIter);

%% 绘制原始信号及其分解的IMF分量
figure('Position', [600, 150, 600, 600]);
subplot(size(anmodes, 1) + 1, 1, 1);
plot(t, da);
xlim([0,max(t)]);
ylabel('Raw', 'fontsize', 9, 'fontname', 'Arial');

for n1 = 1:size(anmodes, 1)
    subplot(size(anmodes, 1) + 1, 1, n1 + 1);
    plot(t, anmodes(n1, :));
    xlim([0,max(t)]);
    ylabel(['IMF' int2str(n1)], 'fontsize', 9, 'fontname', 'Arial');

end

xlabel('Time\itt/h', 'fontsize', 9, 'fontname', 'Arial');

%% 保存CEEMDAN分解结果
xlswrite('CEEMDAN分解结果.xlsx',anmodes');

%% 绘制频谱图
figure('Name', '频谱图', 'Color', 'white');

for i = 1:size(anmodes, 1)
    p = abs(fft(anmodes(i, :)));
    subplot(size(anmodes, 1), 1, i);
    plot((0:L-1) * fs / L, p);
    xlim([0, fs / 2]);
    
    if i == 1
        title('频谱图');
    end
    ylabel(['IMF' int2str(i)]);
end

set(gcf, 'color', 'w'); 

