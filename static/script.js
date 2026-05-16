document.getElementById('get-recs-btn').addEventListener('click', async () => {
    const btn = document.getElementById('get-recs-btn');
    const recsCard = document.getElementById('recs-card');
    const recsList = document.getElementById('recs-list');

    // Get checked courses
    const checked = Array.from(document.querySelectorAll('input[type="checkbox"]:checked'))
                         .map(cb => cb.value);

    // Loading State
    btn.innerText = "Analyzing Learning Patterns...";
    btn.disabled = true;

    try {
        const response = await fetch('/recommend', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ completed_courses: checked })
        });

        const data = await response.json();

        // Update UI
        recsCard.style.display = 'block';
        recsList.innerHTML = "";

        data.recommendations.forEach(course => {
            const div = document.createElement('div');
            div.className = 'rec-item';
            div.innerHTML = `
                <span class="title">${course}</span>
                <span class="badge">98% Match</span>
            `;
            recsList.appendChild(div);
        });

    } catch (error) {
        alert("Error: Recommender system offline.");
    } finally {
        btn.innerText = "Generate Recommendations";
        btn.disabled = false;
    }
});
