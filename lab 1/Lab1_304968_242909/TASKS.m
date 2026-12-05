a = 8;
b = 9;
V = [1/72 0; 0 1/72];
fi = @(x,y) cos(2.*pi.*a.*x).*cos(2.*pi.*b.*y) + 0.7.*sin(pi.*a.*b.*(x - y)) + 0.5.*cos(pi.*(a + 0.5.*a.*b).*x - pi.*b.*y);
n = -36:36;
[XGrid, YGrid] = meshgrid(n, n);
nV = [XGrid(:), YGrid(:)] * V;

%Plot lattice points to see if what we did is correct
figure;
plot(nV(:,1), nV(:,2), 'ko', 'MarkerFaceColor', 'b');
axis equal;
xlabel('nx');
ylabel('ny');
title('Lattice points nV');
grid on;
%Matrix with sampling points on x and y and the sample output fi(nV)
sampleOutput = fi(nV(:,1), nV(:,2));
% Reshape the sample output for visualization
sampleOutputGrid = reshape(sampleOutput, size(XGrid));
% Create a surface plot of the sample output
figure;
surf(XGrid, YGrid, sampleOutputGrid);
xlabel('nx');
ylabel('ny');
zlabel('Sample Output');
title('Surface Plot of Sample Output fi(nV)');
shading interp;
colorbar;
view(2);          % top-down (x–y plane)
%The sampled function using latix Y has worse resolution even at a bigger
%scale than the original
%fast fourier transform:
fftOutput = fft2(sampleOutputGrid);
% Visualize the Fourier transform result
Ny = size(fftOutput,1);
Nx = size(fftOutput,2);

fx = (-Nx/2:Nx/2-1);
fy = (-Ny/2:Ny/2-1);

F_dB = 20*log10(abs(fftshift(fftOutput)) + eps);

figure;
imagesc(fx, fy, F_dB);
axis xy;
axis equal tight;
colorbar;
xlabel('f_x');
ylabel('f_y');
title('Fourier spectrum (dB)');

%compute U:
U = inv(V.');
nU = [XGrid(:), YGrid(:)] * U;
range = 5;   % pick indices where -range <= n <= range
idx = abs(XGrid(:)) <= range & abs(YGrid(:)) <= range;
voronoi(nU(idx,1), nU(idx,2));
axis equal;
grid on;

%% Task 2.a: Temporal Signal Extraction
clear; clc;

c = 26; % 242909
d = 30; % 304968
px_x = 5*c; 
px_y = 5*d;

% Load Video File
videoName = 'task2_orig120fps.avi';
v = VideoReader(videoName);

% Initialize Signal Vector
numFrames = v.NumFrames;
pixelSignal = zeros(numFrames, 1);

%Frame Processing Loop
i = 1;
while hasFrame(v)
    frame = readFrame(v);
    
    % Convert to grayscale to analyze luminance/intensity
    if size(frame, 3) == 3
        frame_gray = rgb2gray(frame);
    else
        frame_gray = frame;
    end
    
    % Store pixel value
    pixelSignal(i) = frame_gray(px_y, px_x);
    i = i + 1;
end

% Visualization
figure;
plot(pixelSignal, 'LineWidth', 1.5, 'Color', [0 0.4470 0.7410]);
grid on;
xlabel('Frame Number');
ylabel('Luminance Intensity (0-255)');
title(['Temporal Signal at Pixel (', num2str(px_x), ',', num2str(px_y), ')']);

xticks(0:10:numFrames);
grid minor;
xlim([0 100]);

xlabel('Frame Number (n)');
ylabel('Luminance Intensity (0-255)');
title(['Detailed Signal at Pixel (', num2str(px_x), ',', num2str(px_y), ')']);
datacursormode on;

%% Task 2.c: Subsampling above Nyquist (20 fps)
new_fs = 20; 
step = 120 / new_fs; % Calculated step to reach target sampling rate

% --- 1. Pixel Signal Analysis ---
% Subsample the temporal signal using the calculated step
subsampledSignal = pixelSignal(1:step:end);
subsampledIndices = 1:step:length(pixelSignal);

figure('Name', 'Task 2.c: Signal sampled at 20 fps');
plot(pixelSignal, 'Color', [0.7 0.7 0.7], 'DisplayName', 'Original (120 fps)');
hold on;
% Plot discrete samples to verify they track the original oscillation
stem(subsampledIndices, subsampledSignal, 'MarkerFaceColor', [0.850 0.325 0.098], 'DisplayName', 'Samples (20 fps)');
grid on; 
xlim([0 150]); % Zoom to confirm no information loss per cycle
legend('Location', 'northeast');
title(['Subsampled Signal at ', num2str(new_fs), ' fps']);

% --- 2. Video Generation ---
outputName = 'Task2c_20fps.avi';
v_in = VideoReader('task2_orig120fps.avi');
v_out = VideoWriter(outputName, 'Uncompressed AVI'); % Use compatible profile
v_out.FrameRate = new_fs;
open(v_out);

% Loop to construct the subsampled video sequence
for k = 1:step:v_in.NumFrames
    img = read(v_in, k);
    writeVideo(v_out, img);
end
close(v_out);
fprintf('Video Task 2.c saved as %s\n', outputName);



%% Task 2.e: Subsampling below Nyquist (5 fps) - Forced Aliasing
new_fs_e = 5; 
step_e = 120 / new_fs_e; % Large step causes undersampling

% --- 1. Aliasing Visualization ---
indices_e = 1:step_e:length(pixelSignal);
subsampled_e = pixelSignal(indices_e);

figure('Name', 'Task 2.e: Temporal Aliasing');
plot(pixelSignal, 'Color', [0.8 0.8 0.8], 'DisplayName', 'Original (120 fps)');
hold on;
% Samples are too sparse to represent the original fundamental frequency
stem(indices_e, subsampled_e, 'g', 'Filled', 'DisplayName', 'Aliased (5 fps)');
grid on; 
xlim([0 500]); % Wider view to observe the incorrect perceived frequency
legend show;
title(['Task 2.e: Aliasing at ', num2str(new_fs_e), ' fps']);

% --- 2. Aliased Video Generation ---
outputNameE = 'Task2e_5fps.avi';
v_out_e = VideoWriter(outputNameE, 'Uncompressed AVI');
v_out_e.FrameRate = new_fs_e;
open(v_out_e);

% The resulting video will exhibit the "wagon-wheel effect"
v_in = VideoReader('task2_orig120fps.avi');
for k = 1:step_e:v_in.NumFrames
    img = read(v_in, k);
    writeVideo(v_out_e, img);
end
close(v_out_e);
fprintf('Video Task 2.e saved as %s\n', outputNameE);