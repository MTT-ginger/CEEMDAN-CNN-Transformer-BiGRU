
%%  清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%%  导入数据（时间序列的单列数据）
train_data = xlsread('hong1x1.xlsx');  % 导入B0005电池数据作为训练集
test_data = xlsread('5号电池.xlsx');   % 导入B0006电池数据作为测试集

%%  数据分析
kim = 2;                      % 延时步长（kim个历史数据作为自变量）
zim =  1;                      % 跨zim个时间点进行预测

%%  划分训练集
num_train_samples = length(train_data);
for i = 1: num_train_samples - kim - zim + 1
    res_train(i, :) = [reshape(train_data(i: i + kim - 1), 1, kim), train_data(i + kim + zim - 1)];
end

%%  划分测试集
num_test_samples = length(test_data);
for i = 1: num_test_samples - kim - zim + 1
    res_test(i, :) = [reshape(test_data(i: i + kim - 1), 1, kim), test_data(i + kim + zim - 1)];
end

%%  数据集分析
outdim = 1;                                  % 最后一列为输出
f_ = size(res_train, 2) - outdim;            % 输入特征维度

%%  划分训练集和测试集
P_train = res_train(:, 1: f_)';
T_train = res_train(:, f_ + 1: end)';
M = size(P_train, 2);

P_test = res_test(:, 1: f_)';
T_test = res_test(:, f_ + 1: end)';
N = size(P_test, 2);

%%  数据归一化
[p_train, ps_input] = mapminmax(P_train, 0, 1);
p_test = mapminmax('apply', P_test, ps_input);

[t_train, ps_output] = mapminmax(T_train, 0, 1);
t_test = mapminmax('apply', T_test, ps_output);

%%  数据平铺
%   将数据平铺成1维数据只是一种处理方式
%   也可以平铺成2维数据，以及3维数据，需要修改对应模型结构
%   但是应该始终和输入层数据结构保持一致
p_train =  double(reshape(p_train, f_, 1, 1, M));
p_test  =  double(reshape(p_test , f_, 1, 1, N));
t_train =  double(t_train)';
t_test  =  double(t_test )';

%%  数据格式转换
for i = 1 : M
    Lp_train{i, 1} = p_train(:, :, 1, i);
end

for i = 1 : N
    Lp_test{i, 1}  = p_test( :, :, 1, i);
end

%% Transformer-BiGRU建模
numChannels = f_;       % 输入的通道数
maxPosition = 256 * 2;       % 最大位置编码
numHeads = 4;                % 自注意力机制中的头数
numKeyChannels = numHeads * 32;  % 每个头的键通道数，总键通道数为128

layers = [
    sequenceInputLayer(numChannels, 'Name', "input")                            % 序列输入层
    positionEmbeddingLayer(numChannels, maxPosition, 'Name', "pos-emb")         % 位置嵌入层
    additionLayer(2, 'Name', "add")                                             % 加法层，用于将输入和位置编码相加
    selfAttentionLayer(numHeads, numKeyChannels, 'AttentionMask', 'causal')     % 自注意力层
    selfAttentionLayer(numHeads, numKeyChannels)                                % 另一个自注意力层
    gruLayer(6, 'Name', "gru1")                                                 % GRU层
    concatenationLayer(1, 2, 'Name', "cat")                                     % 拼接层
    reluLayer('Name', "relu_")                                                  % 激活层
    dropoutLayer(0.01, 'Name', 'dropout')                                       % Dropout层
    indexing1dLayer('Name', "last")                                             % 索引层
    fullyConnectedLayer(outdim)                                              % 全连接层，将输出维度转换为目标维度
    regressionLayer()];                                                      % 回归层

lgraph = layerGraph(layers);
lgraph = connectLayers(lgraph, "input", "add/in2");

%% 添加反向GRU层
flipLayer = FlipLayer("flip");                                 % 反转层
gru2Layer = gruLayer(10, 'Name', "gru2");                      % 反向GRU层

lgraph = addLayers(lgraph, flipLayer);
lgraph = addLayers(lgraph, gru2Layer);
lgraph = connectLayers(lgraph, "input", "flip");
lgraph = connectLayers(lgraph, "flip", "gru2");
lgraph = connectLayers(lgraph, "gru2", "cat/in2");

%% 参数设置
options = trainingOptions('adam', ...               % 优化器选择Adam
    'Plots','training-progress', ...                % 显示训练进度
    'MaxEpochs', 1200, ...                           % 最大训练轮数
    'MiniBatchSize', 256, ...                       % 批次数大小
    'Shuffle', 'every-epoch', ...                   % 每次训练打乱数据集
    'InitialLearnRate', 0.001, ...                   % 初始学习率
    'LearnRateDropFactor', 0.1, ...                 % 学习率下降因子 0.1
    'LearnRateDropPeriod', 850, ...                  % 经过xx次训练后 学习率为 0.01 * 0.1
    'L2Regularization', 0.001,...                   % 正则化系数
    'GradientThreshold', 10, ...                    % 梯度裁剪阈值
    'ExecutionEnvironment', "auto");                % 执行环境选择，优先使用GPU，如果不可用则使用CPU

%% 网络训练
[net,bestInfo] = trainNetwork(Lp_train, t_train,lgraph,options);

%% 查看网络结构
analyzeNetwork(net);

%%  预测
t_sim1 = predict(net, Lp_train); 
t_sim2 = predict(net, Lp_test ); 

%%  数据反归一化
T_sim1 = mapminmax('reverse', t_sim1', ps_output);
T_sim2 = mapminmax('reverse', t_sim2', ps_output);

%%  数据格式转换
T_sim1 = double(T_sim1);
T_sim2 = double(T_sim2);

%% 损失迭代变化曲线
num_iterations = size(bestInfo.TrainingLoss,2);
train_curve = smooth((bestInfo.TrainingLoss),2) ;%% 损失曲线
% 定义角度范围（由内到外）
theta = linspace(0, 2*pi, num_iterations); % 用于闭合圆形
% 转换训练曲线数据为极坐标系下的数据（半径由高到低）
rho = max(train_curve) - train_curve;

% 绘制极坐标图
figure;
polarplot(theta, rho, 'Color', [0.875 0 1], 'LineWidth', 3);
% 设置极坐标图属性
ax = gca;                              % 获取当前轴句柄
ax.RAxis.Label.String = '训练误差';     % 设置半径标签
ax.ThetaAxis.Label.String = '迭代次数'; % 设置角度标签
ax.RAxis.Label.FontSize = 12;          % 设置标签字体大小
ax.ThetaAxis.Label.FontSize = 12;
ax.RLim = [0, max(rho)];               % 设置半径范围
ax.RTick = [];
title('损失迭代变化曲线', 'FontSize', 14);

%% RMSE迭代变化曲线
num_iterations = size(bestInfo.TrainingRMSE,2);
RMSE_curve = smooth((bestInfo.TrainingRMSE),2) ;%% 损失曲线
% 定义角度范围（由内到外）
theta = linspace(0, 2*pi, num_iterations); % 用于闭合圆形
% 转换训练曲线数据为极坐标系下的数据（半径由高到低）
rho = max(RMSE_curve) - RMSE_curve;

% 绘制极坐标图
figure;
polarplot(theta, rho, 'Color', [0 0.25 1], 'LineWidth', 3);
% 设置极坐标图属性
ax = gca;                              % 获取当前轴句柄
ax.RAxis.Label.String = '训练误差';     % 设置半径标签
ax.ThetaAxis.Label.String = '迭代次数'; % 设置角度标签
ax.RAxis.Label.FontSize = 12;          % 设置标签字体大小
ax.ThetaAxis.Label.FontSize = 12;
ax.RLim = [0, max(rho)];       % 设置半径范围
ax.RTick = [];
title('RMSE迭代变化曲线', 'FontSize', 14);

%% 测试集结果
figure;
plotregression(T_test,T_sim2,['回归图']);
figure;
ploterrhist(T_test-T_sim2,['误差直方图']);

%%  均方根误差 RMSE
error1 = sqrt(sum((T_sim1 - T_train).^2)./M);
error2 = sqrt(sum((T_test - T_sim2).^2)./N);

%%
%决定系数
R1 = 1 - norm(T_train - T_sim1)^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test -  T_sim2)^2 / norm(T_test -  mean(T_test ))^2;

%%
%均方误差 MSE
mse1 = sum((T_sim1 - T_train).^2)./M;
mse2 = sum((T_sim2 - T_test).^2)./N;

%%
%RPD 剩余预测残差
SE1=std(T_sim1-T_train);
RPD1=std(T_train)/SE1;

SE=std(T_sim2-T_test);
RPD2=std(T_test)/SE;

%% 平均绝对误差MAE
MAE1 = mean(abs(T_train - T_sim1));
MAE2 = mean(abs(T_test - T_sim2));

% MBE
MBE1 = sum(T_sim1 - T_train) ./ M ;
MBE2 = sum(T_sim2 - T_test ) ./ N ;

%% 平均绝对百分比误差MAPE
MAPE1 = mean(abs((T_train - T_sim1)./T_train));
MAPE2 = mean(abs((T_test - T_sim2)./T_test));

%%  训练集绘图
figure
plot(1:M,T_train,'r-',1:M,T_sim1,'b-','LineWidth',1.5)
legend('B0005真实值','Transformer-BiGRU预测值')
xlabel('B0005-cycle')
ylabel('capacity')
string={'训练集预测结果对比';['(R^2 =' num2str(R1) ' RMSE= ' num2str(error1) ' MSE= ' num2str(mse1) ' RPD= ' num2str(RPD1) ')' ]};
title(string)

%% 误差图
figure
bar((T_sim1 - T_train )./T_train)   
legend('Train-error','FontName', 'Times New Roman')
ylabel('Error','FontName', 'Times New Roman')
xlabel('B0005-cycle','FontName', 'Times New Roman')
set(gca, 'FontName', 'Times New Roman')
xlim([1 M]);

%% 预测集绘图
figure
plot(1:N,T_test,'r-',1:N,T_sim2,'b-','LineWidth',1.5)
legend('B0006真实值','Transformer-BiGRU预测值')
xlabel('B0006-cycle')
ylabel('capacity')
string={'测试集预测结果对比';['(R^2 =' num2str(R2) ' RMSE= ' num2str(error2)  ' MSE= ' num2str(mse2) ' RPD= ' num2str(RPD2) ')']};
title(string)

%% 误差图
figure
bar((T_sim2 - T_test )./T_test)   
legend('Test-error','FontName', 'Times New Roman')
ylabel('Error','FontName', 'Times New Roman')
xlabel('B0006-cycle','FontName', 'Times New Roman')
set(gca, 'FontName', 'Times New Roman')
xlim([1 N]);

%%  对比绘图
True = [T_train T_test];
figure
plot(1: M+N, True, '-','color',[180 60 60]./255,'linewidth',2)
hold on
plot(1: M, T_sim1, '-','color',[60 180 60]./255,'linewidth',1.5)
hold on
plot(M+1: M+N, T_sim2, '-','color',[60 60 255]./255,'linewidth',2)
xline(M, '--b',  'LabelVerticalAlignment', 'middle', 'LabelHorizontalAlignment', 'center','linewidth',1.25);
text(M/3, 1.45, '电容阈值', 'FontSize', 12, 'Color', 'C', 'HorizontalAlignment', 'center','linewidth',1.25);
yline(1.4, '--c',  'LabelVerticalAlignment', 'middle', 'LabelHorizontalAlignment', 'left','linewidth',1.25);
text(M + 30, 1.5, '预测起点', 'FontSize', 12, 'Color', 'b', 'HorizontalAlignment', 'center','linewidth',1.25);
title('Transformer-BiGRU','FontName', 'Times New Roman')
legend('real', 'Transformer-BiGRU train(B0005)', 'Transformer-BiGRU test(B0006)', 'EOL', 'Start','FontName', 'Times New Roman')
xlabel('Cycle','FontName', 'Times New Roman')
ylabel('Capacity','FontName', 'Times New Roman')
set(gca, 'FontName', 'Times New Roman')
grid off

%% 测试集误差图
figure  
ERROR3=T_test-T_sim2;
plot(T_test-T_sim2,'r--','LineWidth',1.5)
xlabel('B0006-cycle','FontName', 'Times New Roman')
ylabel('error','FontName', 'Times New Roman')
title('Test error')
set(gca, 'FontName', 'Times New Roman')
grid on;
legend('Transformer-BiGRU error')

%% 计算整体剩余寿命（单独测试集）
threshold = 1.4;

% 查找首次低于阈值的循环次数
remaining_life = find(T_sim2 < threshold, 1);

if isempty(remaining_life)
    disp('预测数据中未达到失效阈值。');
else
    disp(['单独测试集预测剩余寿命为：', num2str(remaining_life), ' 个循环。']);
end

%% 绘制线性拟合图
%% 训练集拟合效果图
figure
plot(T_train,T_sim1,'*r');
xlabel('真实值')
ylabel('预测值')
string = {'训练集效果图';['R^2_c=' num2str(R1)  '  RMSEC=' num2str(error1) ]};
title(string)
hold on ;h=lsline;
set(h,'LineWidth',1,'LineStyle','-','Color',[1 0 1])

%% 预测集拟合效果图
figure
plot(T_test,T_sim2,'ob');
xlabel('真实值')
ylabel('预测值')
string1 = {'测试集效果图';['R^2_p=' num2str(R2)  '  RMSEP=' num2str(error2) ]};
title(string1)
hold on ;h=lsline();
set(h,'LineWidth',1,'LineStyle','-','Color',[1 0 1])

%% 打印出评价指标
disp(['-----------------------训练集误差计算--------------------------'])
disp(['训练集评价结果如下所示：'])
disp(['平均绝对误差MAE为：',num2str(MAE1)])
disp(['平均偏差误差MBE为：',num2str(MBE1)])
disp(['均方误差MSE为：       ',num2str(mse1)])
disp(['均方根误差RMSE为：  ',num2str(error1)])
disp(['决定系数R^2为：  ',num2str(R1)])
disp(['剩余预测残差RPD为：  ',num2str(RPD1)])
disp(['平均绝对百分比误差MAPE为：  ',num2str(MAPE1)])
grid
disp(['-----------------------测试集误差计算--------------------------'])
disp(['测试集评价结果如下所示：'])
disp(['平均绝对误差MAE为：',num2str(MAE2)])
disp(['平均偏差误差MBE为：',num2str(MBE2)])
disp(['均方误差MSE为：       ',num2str(mse2)])
disp(['均方根误差RMSE为：  ',num2str(error2)])
disp(['决定系数R^2为：  ',num2str(R2)])
disp(['剩余预测残差RPD为：  ',num2str(RPD2)])
disp(['平均绝对百分比误差MAPE为：  ',num2str(MAPE2)])
grid

%% 比较算法误差
Test_all = [];

Test_all=[Test_all;MAE2 MAPE2 mse2 error2 R2];
Test_all=[Test_all;MAE1 MAPE1 mse1 error1 R1];

str={'真实值','测试集','训练集'};
str1=str(2:end);
str2={'MAE','MAPE','MSE','RMSE','R2'};
data_out=array2table(Test_all);
data_out.Properties.VariableNames=str2;
data_out.Properties.RowNames=str1;
disp(data_out)

%% 雷达图
figure('Units', 'pixels', ...
    'Position', [150 150 520 500]);
Test_all1=Test_all./sum(Test_all);  %把各个指标归一化到一个量纲
Test_all1(:,end)=1-Test_all(:,end);
RC=radarChart(Test_all1);
str3={'MAE','MAPE','MSE','RMSE','R2'};
RC.PropName=str3;
RC.ClassName=str1;
RC=RC.draw(); 
RC.legend();
RC.setBkg('FaceColor',[1,1,1])
RC.setRLabel('Color','none')
colorList=[78 101 155;
          181 86 29;
          184 168 207;
          231 188 198;
          253 207 158;
          239 164 132;
          182 118 108]./255;

for n=1:RC.ClassNum
    RC.setPatchN(n,'Color',colorList(n,:),'MarkerFaceColor',colorList(n,:))
end

%%   罗盘图
figure('Units', 'pixels', ...
    'Position', [150 150 920 600]);
t = tiledlayout('flow','TileSpacing','compact');
indicators = {'MAE', 'MAPE', 'MSE', 'RMSE', 'R2', 'MBE'}; % 包含所有指标
for i = 1:numel(indicators)
    nexttile;
    switch indicators{i}
        case 'MAE'
            data = [MAE1, MAE2];
        case 'MAPE'
            data = [MAPE1, MAPE2];
        case 'MSE'
            data = [mse1, mse2];
        case 'RMSE'
            data = [error1, error2];
        case 'R2'
            data = [R1, R2];
        case 'MBE'
            data = [MBE1, MBE2];
    end
    th = linspace(0, 2 * pi, numel(data) + 1);
    r = [data, data(1)];
    [u, v] = pol2cart(th, r);
    M = compass(u, v);
    for j = 1:numel(data)
        M(j).LineWidth = 2;
        M(j).Color = colorList(j, :);
    end
    title(indicators{i});
    set(gca, "FontSize", 10, "LineWidth", 1);
end
legend(M, str1, "FontSize", 10, "LineWidth", 1, 'Box', 'off', 'Location', 'southoutside');
