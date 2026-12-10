function mlp_batch_train(job)
%MLP_BATCH_TRAIN 多个 5 层全连接网络在 GPU 上并行训练（分页矩阵乘法，一次处理 T 个任务）。
%
% 用途：以名义网络 G 的权重为初始化，在各台机器的参考测量上训练。每个“任务”对应一台机器、
% 一个学习率、一个交叉验证折或一组最终训练；全部任务按页并行，互不干扰。全批量、固定步数、
% 没有随机数，同一输入逐位可复现。
%
% job 字段（由 Python 写成 JSON 传入，路径可含中文）：
%   data_file    .mat，字段：
%                W0_1..W0_5 [in,out,T]、b0_1..b0_5 [1,out,T]   初始权重（各任务一页）
%                Xtr [B,din,T]、Ytr [B,dout,T]、ntr [1,T]     训练输入、目标、每任务样本数
%                lrs [1,T]                                   每任务学习率
%                mode = "cv"：Xva [M,din,T]、Yva [M,dout,T]、nva [1,T]、checkpoints [1,K]
%                       输出 val_mse [T,K]（各任务在每个检查步上的验证均方误差）
%                mode = "final"：Xte [N,din,T]、steps [1,T]
%                       输出 Yte [N,dout,T]（各任务在各自步数结束时的测试输出）
%   out_file     .mat 输出路径
%   linear_output  true：输出层线性（偏差网）；false：输出层 tanh（与 G 相同，全量微调）
%   device       "gpu" 或 "cpu"
% 输出里 train_seconds 是训练循环的墙钟时间（不含 GPU 初始化与数据传输）。

if strcmp(job.device, 'gpu')
    parallel.gpu.enableCUDAForwardCompatibility(true);
    g = gpuDevice;
    cast = @(x) gpuArray(single(x));
    sync = @() wait(g);
    gpuName = g.Name;
else
    cast = @double;
    sync = @() [];
    gpuName = "cpu";
end
S = load(job.data_file);
W = cell(1, 5); b = cell(1, 5);
for k = 1:5
    W{k} = cast(S.(['W0_' num2str(k)]));
    b{k} = cast(S.(['b0_' num2str(k)]));
end
T = size(W{1}, 3);
Xtr = cast(S.Xtr); Ytr = cast(S.Ytr);
Mtr = reshape(cast(page_mask(S.ntr, size(Xtr, 1))), size(Xtr, 1), 1, T);   % [B,1,T]，补零行置 0
ninv = reshape(cast(1 ./ max(S.ntr, 1)), 1, 1, T);
lrs = reshape(cast(S.lrs), 1, 1, T);
mW = cell(1,5); vW = cell(1,5); mb = cell(1,5); vb = cell(1,5);
for k = 1:5
    mW{k} = zeros(size(W{k}), 'like', W{k}); vW{k} = mW{k};
    mb{k} = zeros(size(b{k}), 'like', b{k}); vb{k} = mb{k};
end
beta1 = 0.9; beta2 = 0.999; eps = 1e-8;
if isfield(job, 'trainable'), tr = double(job.trainable(:)'); else, tr = ones(1, 5); end   % 各层是否更新（1 更新，0 冻结）
isCv = strcmp(job.mode, 'cv');
if isCv
    Xva = cast(S.Xva); Yva = cast(S.Yva);
    Mva = reshape(cast(page_mask(S.nva, size(Xva, 1))), size(Xva, 1), 1, T);
    nvainv = double(reshape(S.nva, [], 1));
    ck = double(S.checkpoints(:)');
    val_mse = zeros(T, numel(ck));
    nSteps = ck(end);
else
    Xte = cast(S.Xte);
    steps = double(reshape(S.steps, 1, T));
    nSteps = max(steps);
    Yte = zeros(size(Xte, 1), size(Ytr, 2), T, 'like', Xte);
end

sync(); tStart = tic;
% 步数 0 的任务与检查点 0：训练循环从第 1 步开始，这里先求值（输出即初始化网络 G 的输出）
if isCv
    c = find(ck == 0, 1);
    if ~isempty(c)
        val_mse(:, c) = val_error(Xva, Yva, Mva, nvainv, W, b, job.linear_output);
    end
else
    sel = find(steps == 0);
    if ~isempty(sel)
        Yte(:, :, sel) = forward_pages(Xte(:, :, sel), cellidx(W, sel), cellidx(b, sel), job.linear_output);
    end
end
for t = 1:nSteps
    acts = cell(1, 6); acts{1} = Xtr;
    A = Xtr;
    for k = 1:5
        Z = pagemtimes(A, W{k}) + b{k};
        if k < 5 || ~job.linear_output
            A = tanh(Z);
        else
            A = Z;
        end
        acts{k+1} = A;
    end
    D = (2 * ninv) .* ((A - Ytr) .* Mtr);
    gW = cell(1,5); gb = cell(1,5);
    for k = 5:-1:1
        gW{k} = pagemtimes(permute(acts{k}, [2 1 3]), D);
        gb{k} = sum(D, 1);
        if k > 1
            D = pagemtimes(D, permute(W{k}, [2 1 3])) .* (1 - acts{k}.^2);
        end
    end
    for k = 1:5
        mW{k} = beta1 * mW{k} + (1 - beta1) * gW{k};
        vW{k} = beta2 * vW{k} + (1 - beta2) * gW{k}.^2;
        mb{k} = beta1 * mb{k} + (1 - beta1) * gb{k};
        vb{k} = beta2 * vb{k} + (1 - beta2) * gb{k}.^2;
        W{k} = W{k} - tr(k) * lrs .* ((mW{k} / (1 - beta1^t)) ./ (sqrt(vW{k} / (1 - beta2^t)) + eps));
        b{k} = b{k} - tr(k) * lrs .* ((mb{k} / (1 - beta1^t)) ./ (sqrt(vb{k} / (1 - beta2^t)) + eps));
    end
    if isCv
        c = find(ck == t, 1);
        if ~isempty(c)
            val_mse(:, c) = val_error(Xva, Yva, Mva, nvainv, W, b, job.linear_output);
        end
    else
        sel = find(steps == t);
        if ~isempty(sel)
            Yte(:, :, sel) = forward_pages(Xte(:, :, sel), cellidx(W, sel), cellidx(b, sel), job.linear_output);
        end
    end
end
sync(); trainSeconds = toc(tStart);

info = struct('train_seconds', trainSeconds, 'device', job.device, 'gpu_name', gpuName, ...
    'n_tasks', T, 'linear_output', logical(job.linear_output), 'mode', job.mode);
if isCv
    save(job.out_file, 'val_mse', 'info');
else
    Yte = gather(Yte);                      % 从 GPU 取回主机，否则存成不透明的 gpuArray 对象
    save(job.out_file, 'Yte', 'info');
end
end

function M = page_mask(n, B)
M = bsxfun(@le, (1:B)', double(n(:)'));
end

function v = val_error(Xva, Yva, Mva, nvainv, W, b, linearOutput)
e2 = (forward_pages(Xva, W, b, linearOutput) - Yva).^2 .* Mva;
v = double(gather(reshape(sum(sum(e2, [1 2]), 1), [], 1))) .* nvainv;
end

function O = forward_pages(X, W, b, linearOutput)
A = X;
for k = 1:5
    Z = pagemtimes(A, W{k}) + b{k};
    if k < 5 || ~linearOutput
        A = tanh(Z);
    else
        A = Z;
    end
end
O = A;
end

function c = cellidx(c0, sel)
c = cellfun(@(x) x(:, :, sel), c0, 'UniformOutput', false);
end
