%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%                 VIDEO FRAMES DISPLAY
%%%        Reads all frames and shows frame number
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear all
close all
clc

addpath('data')   % ensure MATLAB can see your video file

%% --- Load Video ---
video_file = 'input-video.avi';  % change this to your video name
video = VideoReader(video_file);

numFrames = floor(video.Duration * video.FrameRate);  % total number of frames

%% --- Loop through all frames ---
figure;
for i = 1:numFrames
    frame = read(video, i);      % read i-th frame
    
    % Display the frame
    imshow(frame);
    hold on;
    
    % Overlay the frame number
    text(10, 20, sprintf('Frame %d', i), ...
        'Color', 'yellow', 'FontSize', 14, 'FontWeight', 'bold');
    
    hold off;
    pause;  % small pause so you can see each frame
end