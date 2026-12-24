/**
 * Knows which frame is shown. Follows a video when one is loaded, and otherwise runs on its own clock, so
 * trajectories can be played without the video.
 */
export class Player {
  frame = 0;
  playing = false;
  speed = 1;
  video?: HTMLVideoElement;
  /** Time of the video's first frame, which is not always 0. */
  private firstTime = 0;
  private wanted?: number;
  private timer = 0;
  private listeners = new Set<() => void>();

  constructor(readonly fps: number, readonly lastFrame: number) {}

  /** Call `listener` whenever the frame changes or playing starts or stops. Returns a function that stops this. */
  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** Follow this video from now on. `firstTime` is the media time of its first frame. */
  attach(video: HTMLVideoElement, firstTime: number): void {
    this.pause();
    this.video = video;
    this.firstTime = firstTime;
    this.wanted = undefined;
    video.playbackRate = this.speed;
    const onFrame = (_: number, { mediaTime }: VideoFrameCallbackMetadata) => {
      if (this.video !== video) return;
      // During a jump the frame number is already the new one, but the new picture still has to be drawn.
      if (video.seeking) this.notify();
      else this.show(Math.round((mediaTime - firstTime) * this.fps));
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
    video.onseeked = () => {
      if (this.wanted !== undefined) this.seekVideo(this.wanted);
    };
    video.onplay = video.onpause = () => {
      this.playing = !video.paused;
      // The video can run on a few frames before it stops; go back to the frame the boxes are drawn for.
      if (video.paused && !video.ended) this.seekVideo(this.frame);
      this.notify();
    };
    this.seek(this.frame);
  }

  stop(): void {
    this.pause();
    if (this.video) this.video.onseeked = this.video.onplay = this.video.onpause = null;
    this.video = undefined;
  }

  seek(frame: number): void {
    const target = Math.min(Math.max(Math.round(frame), 0), this.lastFrame);
    if (this.video) this.seekVideo(target);
    this.show(target);
  }

  play(): void {
    if (this.playing) return;
    if (this.frame >= this.lastFrame) this.seek(0);
    if (this.video) {
      void this.video.play();
      return;
    }
    this.playing = true;
    let last = performance.now(), exact = this.frame;
    const tick = (now: number) => {
      if (!this.playing) return;
      if (Math.round(exact) !== this.frame) exact = this.frame;  // someone jumped to another frame
      exact = Math.min(exact + ((now - last) / 1000) * this.fps * this.speed, this.lastFrame);
      last = now;
      this.show(Math.round(exact));
      if (this.frame >= this.lastFrame) this.pause();
      else this.timer = requestAnimationFrame(tick);
    };
    this.timer = requestAnimationFrame(tick);
    this.notify();
  }

  pause(): void {
    if (this.video) this.video.pause();
    cancelAnimationFrame(this.timer);
    this.playing = false;
    this.notify();
  }

  setSpeed(speed: number): void {
    this.speed = speed;
    if (this.video) this.video.playbackRate = speed;
    this.notify();
  }

  /** While one jump is busy, only the latest next one is remembered; dragging the time bar asks for hundreds. */
  private seekVideo(frame: number): void {
    const video = this.video!;
    if (video.seeking) {
      this.wanted = frame;
      return;
    }
    this.wanted = undefined;
    video.currentTime = this.firstTime + (frame + 0.5) / this.fps;
  }

  private show(frame: number): void {
    this.frame = Math.min(Math.max(frame, 0), this.lastFrame);
    this.notify();
  }

  private notify(): void {
    for (const listener of this.listeners) listener();
  }
}

/** Load a video file into the element and return the media time of its first frame. */
export function openVideo(video: HTMLVideoElement, file: File): Promise<number> {
  return new Promise((resolve, reject) => {
    if (video.src) URL.revokeObjectURL(video.src);
    video.onerror = () => reject(new Error("This browser cannot play the video. Try Chrome or Edge, or convert it to MP4 (H.264)."));
    video.requestVideoFrameCallback((_, { mediaTime }) => resolve(mediaTime));
    video.src = URL.createObjectURL(file);
  });
}
