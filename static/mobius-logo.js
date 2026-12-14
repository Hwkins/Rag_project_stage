(() => {
    const canvases = [...document.querySelectorAll("[data-mobius-logo]")];
    if (!canvases.length) return;

    const TAU = Math.PI * 2;
    const EDGE_LENGTH = Math.PI * 4;
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const instances = canvases.map(createInstance);

    function createInstance(canvas) {
        const instance = {
            canvas,
            context: canvas.getContext("2d"),
            width: 0,
            height: 0,
            tiltX: -0.86,
            tiltY: -0.12,
            targetTiltX: -0.86,
            targetTiltY: -0.12,
        };

        const updatePointer = (event) => {
            const bounds = canvas.getBoundingClientRect();
            const x = (event.clientX - bounds.left) / bounds.width - 0.5;
            const y = (event.clientY - bounds.top) / bounds.height - 0.5;
            instance.targetTiltY = -0.12 + x * 0.34;
            instance.targetTiltX = -0.86 - y * 0.24;
        };

        canvas.addEventListener("pointermove", updatePointer);
        canvas.addEventListener("pointerleave", () => {
            instance.targetTiltX = -0.86;
            instance.targetTiltY = -0.12;
        });
        new ResizeObserver(() => resize(instance)).observe(canvas);
        resize(instance);
        return instance;
    }

    function resize(instance) {
        const bounds = instance.canvas.getBoundingClientRect();
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        const width = Math.max(1, Math.round(bounds.width * ratio));
        const height = Math.max(1, Math.round(bounds.height * ratio));

        if (instance.canvas.width !== width || instance.canvas.height !== height) {
            instance.canvas.width = width;
            instance.canvas.height = height;
            instance.width = width;
            instance.height = height;
        }
    }

    function mobiusPoint(u, v) {
        const radius = 1.05;
        const halfAngle = u / 2;
        const radial = radius + v * Math.cos(halfAngle);
        return {
            x: radial * Math.cos(u),
            y: radial * Math.sin(u),
            z: v * Math.sin(halfAngle),
        };
    }

    function rotate(point, tiltX, tiltY) {
        const cosY = Math.cos(tiltY);
        const sinY = Math.sin(tiltY);
        const x1 = point.x * cosY + point.z * sinY;
        const z1 = -point.x * sinY + point.z * cosY;
        const cosX = Math.cos(tiltX);
        const sinX = Math.sin(tiltX);
        return {
            x: x1,
            y: point.y * cosX - z1 * sinX,
            z: point.y * sinX + z1 * cosX,
        };
    }

    function project(point, instance) {
        const scale = Math.min(instance.width, instance.height) * 0.33;
        const perspective = 3.8 / (3.8 - point.z);
        return {
            x: instance.width / 2 + point.x * scale * perspective,
            y: instance.height / 2 + point.y * scale * perspective,
            z: point.z,
        };
    }

    function transformedPoint(u, v, instance) {
        return project(
            rotate(mobiusPoint(u, v), instance.tiltX, instance.tiltY),
            instance,
        );
    }

    function drawHalo(context, instance) {
        const radius = Math.min(instance.width, instance.height) * 0.38;
        const gradient = context.createRadialGradient(
            instance.width / 2,
            instance.height * 0.54,
            radius * 0.25,
            instance.width / 2,
            instance.height * 0.54,
            radius,
        );
        gradient.addColorStop(0, "rgba(214, 168, 63, .22)");
        gradient.addColorStop(0.58, "rgba(214, 168, 63, .09)");
        gradient.addColorStop(1, "rgba(214, 168, 63, 0)");
        context.fillStyle = gradient;
        context.beginPath();
        context.arc(instance.width / 2, instance.height * 0.54, radius, 0, TAU);
        context.fill();
    }

    function drawSurface(context, instance) {
        const segments = instance.width < 150 ? 52 : 88;
        const strips = instance.width < 150 ? 5 : 8;
        const halfWidth = 0.34;
        const quads = [];

        for (let segment = 0; segment < segments; segment += 1) {
            const u0 = segment / segments * TAU;
            const u1 = (segment + 1) / segments * TAU;
            for (let strip = 0; strip < strips; strip += 1) {
                const v0 = -halfWidth + strip / strips * halfWidth * 2;
                const v1 = -halfWidth + (strip + 1) / strips * halfWidth * 2;
                const points = [
                    transformedPoint(u0, v0, instance),
                    transformedPoint(u1, v0, instance),
                    transformedPoint(u1, v1, instance),
                    transformedPoint(u0, v1, instance),
                ];
                quads.push({
                    points,
                    depth: points.reduce((sum, point) => sum + point.z, 0) / 4,
                    u: (u0 + u1) / 2,
                });
            }
        }

        quads.sort((a, b) => a.depth - b.depth);
        for (const quad of quads) {
            const light = Math.max(0, Math.min(1, (quad.depth + 1.1) / 2.2));
            const red = Math.round(91 + light * 47);
            const green = Math.round(16 + light * 15);
            const blue = Math.round(43 + light * 31);
            context.fillStyle = `rgb(${red}, ${green}, ${blue})`;
            context.beginPath();
            context.moveTo(quad.points[0].x, quad.points[0].y);
            for (let index = 1; index < quad.points.length; index += 1) {
                context.lineTo(quad.points[index].x, quad.points[index].y);
            }
            context.closePath();
            context.fill();
        }
    }

    function boundaryPoint(parameter, instance) {
        return transformedPoint(parameter, 0.34, instance);
    }

    function drawBoundary(context, instance, progress) {
        const samples = instance.width < 150 ? 150 : 260;
        context.save();
        context.lineCap = "round";
        context.lineJoin = "round";

        context.beginPath();
        for (let index = 0; index <= samples; index += 1) {
            const point = boundaryPoint(index / samples * EDGE_LENGTH, instance);
            if (index === 0) context.moveTo(point.x, point.y);
            else context.lineTo(point.x, point.y);
        }
        context.strokeStyle = "rgba(214, 168, 63, .22)";
        context.lineWidth = Math.max(1, instance.width * 0.009);
        context.stroke();

        const trailLength = 0.82;
        const trailSegments = 30;
        for (let index = 0; index < trailSegments; index += 1) {
            const start = progress - trailLength * (index + 1) / trailSegments;
            const end = progress - trailLength * index / trailSegments;
            const startPoint = boundaryPoint(normalizeEdge(start), instance);
            const endPoint = boundaryPoint(normalizeEdge(end), instance);
            const opacity = (index + 1) / trailSegments;
            context.beginPath();
            context.moveTo(startPoint.x, startPoint.y);
            context.lineTo(endPoint.x, endPoint.y);
            context.strokeStyle = `rgba(245, 203, 100, ${opacity})`;
            context.lineWidth = Math.max(1.4, instance.width * 0.017);
            context.shadowColor = "rgba(231, 180, 67, .9)";
            context.shadowBlur = Math.max(3, instance.width * 0.055);
            context.stroke();
        }
        context.restore();
    }

    function normalizeEdge(value) {
        return ((value % EDGE_LENGTH) + EDGE_LENGTH) % EDGE_LENGTH;
    }

    function lowerCenterOrigin(instance) {
        let bestParameter = 0;
        let bestScore = -Infinity;
        const samples = 120;

        for (let index = 0; index < samples; index += 1) {
            const parameter = index / samples * EDGE_LENGTH;
            const point = boundaryPoint(parameter, instance);
            const horizontalDistance = Math.abs(point.x - instance.width / 2);
            const score = point.y - horizontalDistance * 0.28;

            if (score > bestScore) {
                bestScore = score;
                bestParameter = parameter;
            }
        }
        return bestParameter;
    }

    function render(instance, time) {
        resize(instance);
        instance.tiltX += (instance.targetTiltX - instance.tiltX) * 0.055;
        instance.tiltY += (instance.targetTiltY - instance.tiltY) * 0.055;
        const context = instance.context;
        context.clearRect(0, 0, instance.width, instance.height);
        drawHalo(context, instance);
        drawSurface(context, instance);
        const speed = reducedMotion.matches ? 0 : time * 0.00115;
        const origin = lowerCenterOrigin(instance);
        drawBoundary(context, instance, normalizeEdge(origin + speed));
    }

    function animate(time) {
        for (const instance of instances) render(instance, time);
        requestAnimationFrame(animate);
    }

    requestAnimationFrame(animate);
})();
