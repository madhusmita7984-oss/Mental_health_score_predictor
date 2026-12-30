
// // const form = document.getElementById("predictionForm");

// // form.addEventListener("submit", async function(event) {

// //     event.preventDefault();

// //     const userData = {
// //         Age: Number(document.getElementById("age").value),
// //         Gender: document.getElementById("gender").value,
// //         Country: document.getElementById("country").value,
// //         Academic_Level: document.getElementById("academic").value,
// //         Most_Used_Platform: document.getElementById("platform").value,
// //         Purpose_Of_Use: document.getElementById("purpose").value,
// //         Avg_Daily_Usage_Hours: Number(document.getElementById("usage").value),
// //         Daily_Unlocks: Number(document.getElementById("unlocks").value),
// //         Study_Hours: Number(document.getElementById("study").value),
// //         Physical_Activity_Hours: Number(document.getElementById("activity").value),
// //         Sleep_Hours_Per_Night: Number(document.getElementById("sleep").value),
// //         Stress_Level: document.getElementById("stress").value
// //     };

// //     const result = document.getElementById("result");

// //     result.innerText = "Generating prediction...";

// //     try {

// //         const response = await fetch(
// //             "http://127.0.0.1:8000/predict",
// //             {
// //                 method: "POST",

// //                 headers: {
// //                     "Content-Type": "application/json"
// //                 },

// //                 body: JSON.stringify(userData)
// //             }
// //         );

// //         if (!response.ok) {
// //             throw new Error("Prediction request failed");
// //         }

// //         const data = await response.json();

// //         result.innerText =
// //             "Predicted Score: " + data.predicted_score;

// //     } catch (error) {

// //         result.innerText =
// //             "Error: Could not connect to the prediction API.";

// //         console.error(error);
// //     }

// // });


// const response = await fetch(
//     "http://127.0.0.1:8000/predict",
//     {
//         method: "POST",
//         headers: {
//             "Content-Type": "application/json"
//         },
//         body: JSON.stringify(userData)
//     }
// );

// if (!response.ok) {

//     const errorData = await response.json();

//     throw new Error(
//         JSON.stringify(errorData.detail)
//     );
// }

// const data = await response.json();

// result.innerText =
//     "Predicted Score: " + data.predicted_score;


const form = document.getElementById("predictionForm");

const result = document.getElementById("result");

const button = document.getElementById("predictBtn");

form.addEventListener("submit", async function(event) {

    event.preventDefault();

    const userData = {

        Age: Number(document.getElementById("age").value),
        Gender: document.getElementById("gender").value,
        Country: document.getElementById("country").value,
        Academic_Level: document.getElementById("academic").value,
        Most_Used_Platform: document.getElementById("platform").value,
        Purpose_Of_Use: document.getElementById("purpose").value,

        Avg_Daily_Usage_Hours:
            Number(document.getElementById("usage").value),

        Daily_Unlocks:
            Number(document.getElementById("unlocks").value),

        Study_Hours:
            Number(document.getElementById("study").value),

        Physical_Activity_Hours:
            Number(document.getElementById("activity").value),

        Sleep_Hours_Per_Night:
            Number(document.getElementById("sleep").value),

        Stress_Level: document.getElementById("stress").value
    };

    button.disabled = true;
    button.innerText = "Predicting...";

    result.innerText = "Please wait...";

    try {

        const response = await fetch(
            "http://127.0.0.1:8000/predict",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(userData)
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                JSON.stringify(data.detail)
            );
        }

        result.innerText =
            "Predicted Score: " + data.predicted_score;

    } catch (error) {

        result.innerText =
            "Prediction failed: " + error.message;

        console.error(error);

    } finally {

        button.disabled = false;
        button.innerText = "Generate Prediction";

    }

});

